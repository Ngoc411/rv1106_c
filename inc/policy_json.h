#ifndef POLICY_JSON_H
#define POLICY_JSON_H

#include <stdbool.h>
#include <stddef.h>

typedef enum {
    JSON_NULL, JSON_BOOL, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT
} json_type_t;

typedef struct {
    json_type_t type;
    size_t next;                 /* first token after this value and its children */
    size_t count;
    char *string;
    double number;
    bool integer;
    bool boolean;
} json_value_t;

typedef struct {
    char *text;
    json_value_t *values;
    size_t count, capacity;
} json_doc_t;

int json_read(json_doc_t *doc, const char *path, char *error, size_t size);
int json_parse(json_doc_t *doc, const char *text, size_t length, char *error, size_t size);
void json_free(json_doc_t *doc);
const json_value_t *json_at(const json_doc_t *doc, const json_value_t *array, size_t i);
const json_value_t *json_get(const json_doc_t *doc, const json_value_t *object, const char *key);
bool json_is(const json_value_t *value, json_type_t type);
bool json_string_is(const json_value_t *value, const char *text);

#endif
