# Source from the board's interactive shell profile. If it already defines cd,
# call rv1106_c_on_enter "$OLDPWD" after a successful cd in that definition.

rv1106_c_on_enter() {
    case "${PWD:-}" in
        "${RV1106_C_DIR:-/root/rv1106_c}"|"${RV1106_C_DIR:-/root/rv1106_c}/"*) ;;
        *) return 0 ;;
    esac
    case "${1:-}" in
        "${RV1106_C_DIR:-/root/rv1106_c}"|"${RV1106_C_DIR:-/root/rv1106_c}/"*) return 0 ;;
    esac

    if command -v fuser >/dev/null 2>&1 && fuser /dev/ttyS2 >/dev/null 2>&1; then
        printf '%s\n' 'rv1106_c: /dev/ttyS2 is busy, skipping EEPROM lock' >&2
    elif ! "${RV1106_C_DIR:-/root/rv1106_c}/build/esp_link" quiet lock_eeprom; then
        printf '%s\n' 'rv1106_c: EEPROM lock did not complete' >&2
    fi

    local gamepad_blt="${RV1106_C_DIR:-/root/rv1106_c}/build/gamepad_blt"
    if [ -x "$gamepad_blt" ]; then
        sh -c 'nohup "$1" </dev/null >>/tmp/gamepad_blt.log 2>&1 &' sh "$gamepad_blt"
        "$gamepad_blt" status || :
    else
        printf '%s\n' 'rv1106_c: build/gamepad_blt is missing or not executable' >&2
    fi
    return 0
}

case $- in
    *i*)
        if [ "${rv1106_c_shell_loaded:-}" != 1 ]; then
            rv1106_c_shell_loaded=1
            case "$(LC_ALL=C command -V cd)" in
                *builtin*)
                    cd() {
                        command cd "$@" || return
                        rv1106_c_on_enter "$OLDPWD"
                    }
                    ;;
            esac
            rv1106_c_on_enter
        fi
        ;;
esac
