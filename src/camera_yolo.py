#!/usr/bin/env python3
"""Attach the native RKNN detector to the existing camera streamer."""
import ctypes as C
import os
import sys
import threading
import time
from pathlib import Path

# The launcher sets cwd to the directory containing the board's camera service.
sys.path.insert(0, os.getcwd())
import camera_stream as camera


class Box(C.Structure):
    _fields_ = [(name, C.c_float) for name in ('left', 'top', 'right', 'bottom', 'confidence')]


class Detector:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.period = 1 / float(os.environ['RV1106_YOLO_FPS'])
        self.model = os.fsencode(os.environ['RV1106_YOLO_MODEL'])
        self.native = C.CDLL(str(Path(__file__).with_name('libcamera_yolo.so')))
        self.native.camera_yolo_open.argtypes = [C.c_char_p, C.c_char_p]
        self.native.camera_yolo_open.restype = C.c_void_p
        self.native.camera_yolo_close.argtypes = [C.c_void_p]
        self.native.camera_yolo_close.restype = None
        self.native.camera_yolo_detect.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_int, C.c_int,
                                                   C.POINTER(Box), C.c_size_t, C.c_char_p]
        self.native.camera_yolo_detect.restype = C.c_int
        self.native.camera_yolo_draw.argtypes = [C.c_void_p, C.c_int, C.c_int, C.POINTER(Box), C.c_size_t]
        self.native.camera_yolo_draw.restype = None
        self.cv = threading.Condition()
        self.pending = None
        self.running = True
        self.next_frame = 0
        self.latest = None
        self.completed, self.last_ms = 0, 0.0
        self.state = 'starting'
        self.thread = threading.Thread(target=self.work, name='yolo-npu', daemon=True)
        self.thread.start()

    def work(self):
        error = C.create_string_buffer(256)
        handle = self.native.camera_yolo_open(self.model, error)
        if not handle:
            with self.cv:
                self.state = 'unavailable'
                self.running = False
                self.pending = None
            print('WARNING: YOLO NPU unavailable:', error.value.decode(errors='replace'), flush=True)
            return
        try:
            with self.cv:
                self.state = 'RKNN NPU'
            print('YOLO RKNN NPU ready (576x352 INT8, low priority, %g fps limit)' % (1 / self.period), flush=True)
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.pending is not None or not self.running)
                    if not self.running:
                        return
                    frame, stamp = self.pending
                    self.pending = None
                    self.next_frame = time.monotonic() + self.period
                start = time.monotonic()
                boxes = (Box * 32)()
                count = self.native.camera_yolo_detect(handle, frame, len(frame), self.width, self.height,
                                                       boxes, len(boxes), error)
                if count < 0:
                    with self.cv:
                        self.state = 'failed'
                        self.running = False
                        self.pending = None
                        self.latest = None
                    print('WARNING: YOLO NPU stopped:', error.value.decode(errors='replace'), flush=True)
                    return
                with self.cv:
                    self.completed += 1
                    self.last_ms = (time.monotonic() - start) * 1000
                    self.latest = stamp, boxes, count
        finally:
            self.native.camera_yolo_close(handle)

    def draw(self, frame):
        now = time.monotonic()
        with self.cv:
            if self.running and now >= self.next_frame:
                self.pending = (frame, now)
                self.cv.notify()
            latest = self.latest
        if not latest:
            return frame
        stamp, boxes, count = latest
        if count == 0 or now - stamp > max(1, 2 * self.period):
            return frame
        output = bytearray(frame)
        data = (C.c_uint8 * len(output)).from_buffer(output)
        self.native.camera_yolo_draw(data, self.width, self.height, boxes, count)
        return output

    def status(self):
        with self.cv:
            latest = self.latest
            count = latest[2] if latest and time.monotonic() - latest[0] <= max(1, 2 * self.period) else 0
            return {'backend': self.state, 'frames': self.completed, 'people': count,
                    'frame_ms': round(self.last_ms, 2), 'fps_limit': 1 / self.period}

    def close(self):
        with self.cv:
            self.running = False
            self.pending = None
            self.cv.notify()
        self.thread.join(timeout=2)


class Encoder:
    def __init__(self, encoder, detector):
        self.encoder, self.detector = encoder, detector
        self.busy, self.proc = encoder.busy, encoder.proc

    @property
    def error(self):
        return self.encoder.error

    def feed(self, frame):
        self.encoder.feed(self.detector.draw(frame))


class App(camera.App):
    def __init__(self, args):
        super().__init__(args)
        try:
            self.detector = Detector(self.width, self.height)
        except (KeyError, OSError, ValueError, AttributeError) as e:
            self.detector = None
            print('WARNING: YOLO NPU unavailable:', e, flush=True)

    def loop(self, cam, encoder):
        return super().loop(cam, Encoder(encoder, self.detector) if self.detector else encoder)

    def run(self):
        try:
            return super().run()
        finally:
            if self.detector:
                self.detector.close()

    def status(self):
        result = super().status()
        state = self.detector.status() if self.detector else {'backend': 'unavailable'}
        result['yolo'] = state
        caption = 'YOLO ' + state['backend']
        if state['backend'] == 'RKNN NPU':
            caption += ' | people %d | %.1f ms' % (state['people'], state['frame_ms'])
        result['message'] = ' | '.join(filter(None, (result['message'], caption)))
        return result


if __name__ == '__main__':
    camera.App = App
    camera.main()
