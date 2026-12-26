#include "policy_json.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    json_doc_t *doc;
    char *p, *end;
} parser_t;

bool json_is(const json_value_t *value, json_type_t type)
{
    return value && value->type == type;
}

bool json_string_is(const json_value_t *value, const char *text)
{
    return json_is(value, JSON_STRING) && strcmp(value->string, text) == 0;
}

static void whitespace(parser_t *parser)
{
    while (parser->p < parser->end && strchr(" \t\r\n", *parser->p) && *parser->p)
        ++parser->p;
}

static bool take(parser_t *parser, char c)
{
    if (parser->p == parser->end || *parser->p != c)
        return false;
    ++parser->p;
    return true;
}

static int hex4(parser_t *parser)
{
    int result = 0;
    for (int i = 0; i < 4; ++i) {
        if (parser->p == parser->end)
            return -1;
        char c = *parser->p++;
        int digit = c >= '0' && c <= '9' ? c - '0' :
                    c >= 'a' && c <= 'f' ? c - 'a' + 10 :
                    c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (digit < 0)
            return -1;
        result = result * 16 + digit;
    }
    return result;
}

static char *utf8(char *out, unsigned code)
{
    if (code <= 0x7f) {
        *out++ = (char)code;
        return out;
    }
    if (code <= 0x7ff) {
        *out++ = (char)(0xc0 | (code >> 6));
    } else {
        if (code <= 0xffff)
            *out++ = (char)(0xe0 | (code >> 12));
        else {
            *out++ = (char)(0xf0 | (code >> 18));
            *out++ = (char)(0x80 | ((code >> 12) & 0x3f));
        }
        *out++ = (char)(0x80 | ((code >> 6) & 0x3f));
    }
    *out++ = (char)(0x80 | (code & 0x3f));
    return out;
}

static char *string(parser_t *parser)
{
    char *start = parser->p, *out = start;
    while (parser->p < parser->end) {
        unsigned char c = (unsigned char)*parser->p++;
        if (c == '"') {
            *out = 0;
            return start;
        }
        if (c < 0x20)
            return NULL;
        if (c != '\\') {
            *out++ = (char)c;
            continue;
        }
        if (parser->p == parser->end)
            return NULL;
        c = (unsigned char)*parser->p++;
        if (c == 'u') {
            int code = hex4(parser);
            if (code >= 0xd800 && code <= 0xdbff) {
                if (!take(parser, '\\') || !take(parser, 'u'))
                    return NULL;
                int low = hex4(parser);
                if (low < 0xdc00 || low > 0xdfff)
                    return NULL;
                code = 0x10000 + (code - 0xd800) * 1024 + low - 0xdc00;
            }
            if (code <= 0 || (code >= 0xdc00 && code <= 0xdfff))
                return NULL;
            out = utf8(out, (unsigned)code);
            continue;
        }
        const char escapes[] = "\"\\/bfnrt";
        const char *escape = c ? strchr(escapes, c) : NULL;
        if (!escape)
            return NULL;
        *out++ = "\"\\/\b\f\n\r\t"[escape - escapes];
    }
    return NULL;
}

static bool digit(parser_t *parser)
{
    return parser->p < parser->end && *parser->p >= '0' && *parser->p <= '9';
}

static bool number(parser_t *parser, json_value_t *value)
{
    char *start = parser->p;
    take(parser, '-');
    if (!digit(parser))
        return false;
    if (!take(parser, '0')) {
        do { ++parser->p; } while (digit(parser));
    }
    value->integer = true;
    if (take(parser, '.')) {
        value->integer = false;
        if (!digit(parser))
            return false;
        do { ++parser->p; } while (digit(parser));
    }
    if (take(parser, 'e') || take(parser, 'E')) {
        value->integer = false;
        if (!take(parser, '+'))
            take(parser, '-');
        if (!digit(parser))
            return false;
        do { ++parser->p; } while (digit(parser));
    }
    char *end;
    value->number = strtod(start, &end);
    return end == parser->p && isfinite(value->number);
}

static bool literal(parser_t *parser, const char *text)
{
    size_t n = strlen(text);
    if ((size_t)(parser->end - parser->p) < n || memcmp(parser->p, text, n))
        return false;
    parser->p += n;
    return true;
}

static bool value(parser_t *parser, unsigned depth)
{
    json_doc_t *doc = parser->doc;
    whitespace(parser);
    if (parser->p == parser->end || depth == 64)
        return false;
    if (doc->count == doc->capacity) {
        if (doc->capacity > SIZE_MAX / 2 / sizeof(*doc->values))
            return false;
        size_t capacity = doc->capacity ? doc->capacity * 2 : 32;
        json_value_t *values = realloc(doc->values, capacity * sizeof(*values));
        if (!values)
            return false;
        doc->values = values;
        doc->capacity = capacity;
    }
    size_t index = doc->count++;
    json_value_t item = {0};
    char c = *parser->p;
    if (c == '{' || c == '[') {
        ++parser->p;
        bool object = c == '{';
        item.type = object ? JSON_OBJECT : JSON_ARRAY;
        char close = object ? '}' : ']';
        whitespace(parser);
        if (!take(parser, close)) {
            do {
                whitespace(parser);
                if (object) {
                    if (parser->p == parser->end || *parser->p != '"' ||
                        !value(parser, depth + 1))
                        return false;
                    whitespace(parser);
                    if (!take(parser, ':'))
                        return false;
                }
                if (!value(parser, depth + 1))
                    return false;
                ++item.count;
                whitespace(parser);
            } while (take(parser, ','));
            if (!take(parser, close))
                return false;
        }
    } else if (take(parser, '"')) {
        item.type = JSON_STRING;
        item.string = string(parser);
        if (!item.string)
            return false;
    } else if (literal(parser, "null")) {
        item.type = JSON_NULL;
    } else if (literal(parser, "true") || literal(parser, "false")) {
        item.type = JSON_BOOL;
        item.boolean = c == 't';
    } else {
        item.type = JSON_NUMBER;
        if (!number(parser, &item))
            return false;
    }
    item.next = doc->count;
    doc->values[index] = item;
    return true;
}

void json_free(json_doc_t *doc)
{
    free(doc->values);
    free(doc->text);
    *doc = (json_doc_t){0};
}

int json_parse(json_doc_t *doc, const char *text, size_t length, char *error, size_t size)
{
    *doc = (json_doc_t){0};
    if (length == SIZE_MAX || !(doc->text = malloc(length + 1))) {
        snprintf(error, size, "out of memory reading JSON");
        return -1;
    }
    memcpy(doc->text, text, length);
    doc->text[length] = 0;
    parser_t parser = {doc, doc->text, doc->text + length};
    bool valid = value(&parser, 0);
    whitespace(&parser);
    if (valid && parser.p == parser.end)
        return 0;
    snprintf(error, size, "invalid JSON near byte %zu", (size_t)(parser.p - doc->text));
    json_free(doc);
    return -1;
}

int json_read(json_doc_t *doc, const char *path, char *error, size_t size)
{
    *doc = (json_doc_t){0};
    FILE *file = fopen(path, "rb");
    if (!file) {
        snprintf(error, size, "%s: %s", path, strerror(errno));
        return -1;
    }
    long length = fseek(file, 0, SEEK_END) == 0 ? ftell(file) : -1;
    /* A policy or normalizer is a small text file. */
    if (length < 0 || length > 32 * 1024 * 1024 || fseek(file, 0, SEEK_SET) != 0) {
        snprintf(error, size, "%s: cannot determine a supported JSON file size", path);
        fclose(file);
        return -1;
    }
    char *text = malloc((size_t)length + 1);
    int result = -1;
    if (text && fread(text, 1, (size_t)length, file) == (size_t)length)
        result = json_parse(doc, text, (size_t)length, error, size);
    else
        snprintf(error, size, "%s: cannot read JSON", path);
    free(text);
    fclose(file);
    return result;
}

const json_value_t *json_at(const json_doc_t *doc, const json_value_t *array, size_t i)
{
    if (!json_is(array, JSON_ARRAY) || i >= array->count)
        return NULL;
    const json_value_t *child = array + 1;
    while (i--)
        child = doc->values + child->next;
    return child;
}

const json_value_t *json_get(const json_doc_t *doc, const json_value_t *object, const char *key)
{
    if (!json_is(object, JSON_OBJECT))
        return NULL;
    const json_value_t *found = NULL;
    for (const json_value_t *child = object + 1; child < doc->values + object->next;) {
        const json_value_t *item = child + 1;
        if (strcmp(key, child->string) == 0)
            found = item;
        child = doc->values + item->next;
    }
    return found;
}
