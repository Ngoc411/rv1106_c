#include "policy_mlp.h"
#include "policy_json.h"

#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef const json_value_t value_t;
typedef const json_doc_t doc_t;

static int fail(char *error, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    vsnprintf(error, POLICY_ERROR_SIZE, format, args);
    va_end(args);
    return -1;
}

static bool regular(const char *path)
{
    struct stat info;
    return stat(path, &info) == 0 && S_ISREG(info.st_mode);
}

static int resolve_one(const char *arg, char path[PATH_MAX])
{
    char candidate[PATH_MAX];
    struct stat info;
    if (stat(arg, &info) != 0)
        return -1;
    if (S_ISDIR(info.st_mode)) {
        int n = snprintf(candidate, sizeof(candidate), "%s/policy.json", arg);
        if (n < 0 || n >= (int)sizeof(candidate))
            return -1;
        arg = candidate;
    }
    return regular(arg) && realpath(arg, path) ? 0 : -1;
}

/* here/models/NAME or here/models/GROUP/NAME, NAME = the last part of arg; only when there is exactly one */
static int resolve_name(const char *arg, const char *here, char path[PATH_MAX])
{
    const char *slash = strrchr(arg, '/'), *name = slash ? slash + 1 : arg;
    char models[PATH_MAX], candidate[PATH_MAX];
    int n = snprintf(models, sizeof(models), "%s/models", here), found = 0;
    if (!*name || name[0] == '.' || n < 0 || n >= (int)sizeof(models))
        return -1;
    DIR *dir = opendir(models);
    if (!dir)
        return -1;
    struct dirent *group;
    while ((group = readdir(dir))) {                /* "." is models/ itself */
        if (group->d_name[0] == '.' && group->d_name[1])
            continue;
        char one[PATH_MAX];
        n = snprintf(candidate, sizeof(candidate), "%s/%s/%s/policy.json", models, group->d_name, name);
        if (n < 0 || n >= (int)sizeof(candidate) || resolve_one(candidate, one) != 0)
            continue;
        if (found && strcmp(one, path) != 0) {
            fprintf(stderr, "%s is in more than one folder of models/: give the whole path\n", name);
            found = 2;
            break;
        }
        strcpy(path, one);
        found = 1;
    }
    closedir(dir);
    return found == 1 ? 0 : -1;
}

int policy_resolve(const char *arg, const char *here, char path[PATH_MAX])
{
    if (resolve_one(arg, path) == 0)
        return 0;
    if (arg[0] == '/' || !here)
        return -1;
    char full[PATH_MAX];
    int n = snprintf(full, sizeof(full), "%s/%s", here, arg);
    if (n >= 0 && n < (int)sizeof(full) && resolve_one(full, path) == 0)
        return 0;
    return resolve_name(arg, here, path);
}

static int file_relative(const char *base, value_t *value, char out[PATH_MAX])
{
    if (!json_is(value, JSON_STRING))
        return -1;
    const char *slash = strrchr(base, '/');
    int dir = slash ? (int)(slash - base + 1) : 0;
    int n = value->string[0] == '/' ? snprintf(out, PATH_MAX, "%s", value->string) :
            snprintf(out, PATH_MAX, "%.*s%s", dir, base, value->string);
    return n >= 0 && n < PATH_MAX && regular(out) ? 0 : -1;
}

static bool is_number(value_t *v)
{
    return json_is(v, JSON_NUMBER) && isfinite(v->number);
}

static bool optional(value_t *v)
{
    return !v || json_is(v, JSON_NULL);
}

static bool named(const char *key, const char *names)
{
    while (*names) {
        size_t n = strcspn(names, " ");
        if (strlen(key) == n && strncmp(key, names, n) == 0)
            return true;
        names += n;
        if (*names)
            ++names;
    }
    return false;
}

static bool keys(doc_t *doc, value_t *object, const char *names)
{
    if (!json_is(object, JSON_OBJECT))
        return false;
    for (value_t *key = object + 1; key < doc->values + object->next;
         key = doc->values + (key + 1)->next) {
        if (!named(key->string, names))
            return false;
    }
    return true;
}

/* the keys of an obs term: its own, and those every term may have */
static bool term_keys(doc_t *doc, value_t *item, const char *names)
{
    char all[160];
    snprintf(all, sizeof(all), "%s select clip scale", names);
    return keys(doc, item, all);
}

static bool array_numbers(doc_t *doc, value_t *v, double *out, size_t count)
{
    if (!json_is(v, JSON_ARRAY) || v->count != count)
        return false;
    value_t *item = v + 1;
    for (size_t i = 0; i < count; ++i, item = doc->values + item->next) {
        if (!is_number(item))
            return false;
        out[i] = item->number;
    }
    return true;
}

static bool range(doc_t *doc, value_t *v, double out[2])
{
    return array_numbers(doc, v, out, 2) && out[0] <= out[1];
}

static bool angle(doc_t *doc, value_t *obj, const char *name, double *result)
{
    char deg[20], rad[20];
    snprintf(deg, sizeof(deg), "%s_deg", name);
    snprintf(rad, sizeof(rad), "%s_rad", name);
    value_t *as_is = json_get(doc, obj, name);
    value_t *radians = json_get(doc, obj, rad);
    value_t *degrees = json_get(doc, obj, deg);
    if ((as_is != NULL) + (radians != NULL) + (degrees != NULL) != 1)
        return false;
    value_t *v = as_is ? as_is : radians ? radians : degrees;
    if (!is_number(v))
        return false;
    *result = degrees ? v->number * (M_PI / 180.0) : v->number;
    return true;
}

static bool angle_pair(doc_t *doc, value_t *v, double *hip, double *knee)
{
    return keys(doc, v, "hip hip_rad hip_deg knee knee_rad knee_deg") &&
           angle(doc, v, "hip", hip) && angle(doc, v, "knee", knee);
}

static int actions_and_gains(policy_config_t *cfg, doc_t *doc, value_t *top, char *error)
{
    value_t *actions = json_get(doc, top, "actions");
    if (!json_is(actions, JSON_ARRAY) || actions->count == 0 || actions->count > ESP_ACTION_COUNT)
        return fail(error, "actions must list 1 to %d joints", ESP_ACTION_COUNT);
    cfg->n_actions = actions->count;
    unsigned seen = 0;
    for (size_t i = 0; i < cfg->n_actions; ++i) {
        value_t *entry = json_at(doc, actions, i);
        value_t *joint = json_get(doc, entry, "joint");
        value_t *scale = json_get(doc, entry, "scale"), *scale_neg = json_get(doc, entry, "scale_neg");
        value_t *own_clip = json_get(doc, entry, "clip");
        double bounds[2] = {NAN, NAN};          /* NAN: +-action_clip, set below */
        if (!keys(doc, entry, "joint scale scale_neg clip") || !json_is(joint, JSON_STRING) || !is_number(scale) ||
            (scale_neg && !is_number(scale_neg)) || (own_clip && !range(doc, own_clip, bounds)))
            return fail(error, "action %zu requires joint and numeric scale (optional numeric scale_neg, clip [lo, hi])",
                        i);
        if (own_clip && !(bounds[0] < 0 && bounds[1] > 0))
            return fail(error, "action %zu clip [lo, hi] must contain 0", i);
        cfg->clip_lo[i] = bounds[0];
        cfg->clip_hi[i] = bounds[1];
        int j = 0;
        while (j < ESP_ACTION_COUNT && strcmp(ESP_ACTION_NAMES[j], joint->string) != 0)
            ++j;
        if (j == ESP_ACTION_COUNT || (seen & (1u << j)))
            return fail(error, "unknown or duplicate action joint %s", joint->string);
        cfg->joint[i] = j;
        cfg->scale[i] = scale->number;
        cfg->scale_neg[i] = scale_neg ? scale_neg->number : scale->number;
        seen |= 1u << j;
    }

    value_t *clip = json_get(doc, top, "action_clip");
    if (!clip || (!json_is(clip, JSON_NULL) && (!is_number(clip) || clip->number <= 0)))
        return fail(error, "action_clip must be null or positive");
    cfg->clip = json_is(clip, JSON_NULL) ? INFINITY : clip->number;
    for (size_t i = 0; i < cfg->n_actions; ++i)
        if (isnan(cfg->clip_lo[i])) {
            cfg->clip_lo[i] = -cfg->clip;
            cfg->clip_hi[i] = cfg->clip;
        }
    value_t *hz = json_get(doc, top, "action_filter_hz");
    value_t *alpha = json_get(doc, top, "action_filter_alpha");
    cfg->filter = !optional(hz) || !optional(alpha);
    for (size_t i = 0; i < cfg->n_actions; ++i)
        cfg->alpha[i] = 1;
    if (!optional(hz)) {
        if (!is_number(hz) || hz->number <= 0 || !optional(alpha))
            return fail(error, "action_filter_hz must be positive and excludes action_filter_alpha");
        for (size_t i = 0; i < cfg->n_actions; ++i)
            cfg->alpha[i] = 1 - exp(-2 * M_PI * hz->number * cfg->period);
    } else if (!optional(alpha)) {
        if (is_number(alpha)) {
            for (size_t i = 0; i < cfg->n_actions; ++i)
                cfg->alpha[i] = alpha->number;
        } else if (!array_numbers(doc, alpha, cfg->alpha, cfg->n_actions)) {
            return fail(error, "action_filter_alpha needs one number or one per action");
        }
        for (size_t i = 0; i < cfg->n_actions; ++i)
            if (cfg->alpha[i] <= 0 || cfg->alpha[i] > 1)
                return fail(error, "action_filter_alpha values must be in (0, 1]");
    }
    for (size_t i = 0; i < cfg->n_actions; ++i)
        cfg->smooth |= cfg->alpha[i] < 1;

    value_t *gains = json_get(doc, top, "gains");
    const char *groups[] = {"hip", "knee", "wheel"};
    if (!keys(doc, gains, "hip knee wheel"))
        return fail(error, "gains requires hip, knee and wheel");
    for (size_t i = 0; i < 3; ++i) {
        value_t *pair = json_get(doc, gains, groups[i]);
        double kv[2];
        if (!array_numbers(doc, pair, kv, 2) || !pair[1].integer || !(doc->values + pair[1].next)->integer ||
            kv[0] < 0 || kv[0] > UINT16_MAX || kv[1] < 0 || kv[1] > UINT16_MAX)
            return fail(error, "gains %s must be two integers in 0..65535", groups[i]);
        cfg->gains[i * 2] = cfg->gains[i * 2 + 1] = (esp_gains_t){(uint16_t)kv[0], (uint16_t)kv[1]};
    }
    return 0;
}

static bool term_parameters(policy_config_t *cfg, doc_t *doc, value_t *item, obs_term_t *term)
{
    switch (term->kind) {
    case OBS_JOINT_POS: {
        value_t *ref = json_get(doc, item, "ref");
        if (!term_keys(doc, item, "name ref"))
            return false;
        if (json_string_is(ref, "default_pose")) {
            memcpy(term->reference, cfg->pose, sizeof(cfg->pose));
            return true;
        }
        double hip, knee;
        if (!angle_pair(doc, ref, &hip, &knee))
            return false;
        term->reference[0] = term->reference[1] = hip + cfg->joint_zero[0];
        term->reference[2] = term->reference[3] = knee + cfg->joint_zero[1];
        return true;
    }
    case OBS_PITCH_ERROR:
    case OBS_HIP_ERROR:
    case OBS_KNEE_ERROR:
        if (!term_keys(doc, item, "name ref ref_rad ref_deg") || !angle(doc, item, "ref", term->reference))
            return false;
        if (term->kind == OBS_HIP_ERROR || term->kind == OBS_KNEE_ERROR)
            term->reference[0] += cfg->joint_zero[term->kind == OBS_KNEE_ERROR];
        return true;
    case OBS_HEIGHT_INPUT: {
        /* {"name": "height_input", "neutral_mm": 100, "scale_mm": 15}; the limits are those of config/limits.h, or for
         * a robot of another size "limits_mm": [90, 160], "rate_mm_s": 50. range_mm and slew_mm_s (the training) are
         * allowed and ignored */
        policy_height_t *h = &cfg->height;
        value_t *neutral = json_get(doc, item, "neutral_mm"), *scale = json_get(doc, item, "scale_mm");
        if (!term_keys(doc, item, "name neutral_mm scale_mm range_mm slew_mm_s limits_mm rate_mm_s") || !is_number(neutral) ||
            !is_number(scale))
            return false;
        h->neutral_mm = neutral->number;
        h->scale_mm = scale->number;
        value_t *limits = json_get(doc, item, "limits_mm"), *rate = json_get(doc, item, "rate_mm_s");
        double mm[2] = {HEIGHT_MIN_MM, HEIGHT_MAX_MM};
        if ((limits && !range(doc, limits, mm)) || (rate && (!is_number(rate) || rate->number <= 0)))
            return false;
        h->min_mm = mm[0];
        h->max_mm = mm[1];
        h->rate_mm_s = rate ? rate->number : HEIGHT_RATE_MM_S;
        return h->scale_mm > 0 && h->neutral_mm > 0 && h->min_mm > 0 &&
               h->neutral_mm >= h->min_mm && h->neutral_mm <= h->max_mm;     /* else it would move at the start */
    }
    case OBS_HEIGHT: {
        value_t *v = json_get(doc, item, "value"), *lim = json_get(doc, item, "range");
        double limits[2];
        if (!term_keys(doc, item, "name value range") || !is_number(v) ||
            (!optional(lim) && (!range(doc, lim, limits) || v->number < limits[0] || v->number > limits[1])))
            return false;
        term->reference[0] = v->number;
        return true;
    }
    case OBS_CONSTANT: {
        /* {"name": "constant", "value": 0.1} or {"name": "constant", "value": [0, 0, 0.1]} */
        value_t *v = json_get(doc, item, "value");
        if (!term_keys(doc, item, "name value"))
            return false;
        if (is_number(v)) {
            term->constant[0] = v->number;
            term->source = 1;
            return true;
        }
        term->source = json_is(v, JSON_ARRAY) ? v->count : 0;
        return term->source >= 1 && term->source <= POLICY_TERM_MAX &&
               array_numbers(doc, v, term->constant, term->source);
    }
    default:
        return json_is(item, JSON_STRING) || term_keys(doc, item, "name");
    }
}

/* "select": [4, 5, 0], or column names such as ["vel_left_wheel"]: which values of the term, in this order
 * "clip": [lo, hi]            then the limits
 * "scale": 0.05 or a list     then the factors (one per selected value) */
static bool term_modifiers(doc_t *doc, value_t *item, obs_term_t *term)
{
    term->width = term->source;
    term->clip[0] = -INFINITY;
    term->clip[1] = INFINITY;
    for (size_t i = 0; i < POLICY_TERM_MAX; ++i) {
        term->select[i] = (unsigned char)i;
        term->scale[i] = 1;
    }
    if (json_is(item, JSON_STRING))
        return true;
    value_t *select = json_get(doc, item, "select"), *clip = json_get(doc, item, "clip");
    value_t *scale = json_get(doc, item, "scale");
    term->custom = !optional(select) || !optional(clip) || !optional(scale);
    if (!optional(select)) {
        if (!json_is(select, JSON_ARRAY) || !select->count || select->count > POLICY_TERM_MAX)
            return false;
        term->width = select->count;
        value_t *entry = select + 1;
        for (size_t i = 0; i < term->width; ++i, entry = doc->values + entry->next) {
            size_t j = 0;
            if (json_is(entry, JSON_STRING)) {
                const char *const *columns = POLICY_TERMS[term->kind].columns;
                while (j < term->source && j < ESP_ACTION_COUNT &&
                       !(columns[j] && strcmp(columns[j], entry->string) == 0))
                    ++j;
                if (j == ESP_ACTION_COUNT)
                    return false;
            } else if (is_number(entry) && entry->integer && entry->number >= 0 &&
                       entry->number < (double)term->source) {
                j = (size_t)entry->number;
            } else {
                return false;
            }
            if (j >= term->source)
                return false;
            term->select[i] = (unsigned char)j;
        }
    }
    if (!optional(clip) && !range(doc, clip, term->clip))
        return false;
    if (is_number(scale)) {
        for (size_t i = 0; i < term->width; ++i)
            term->scale[i] = scale->number;
        return true;
    }
    return optional(scale) || array_numbers(doc, scale, term->scale, term->width);
}

/* obs.terms (stacked per frame), then obs.context (appended once after the history) */
static int terms(policy_config_t *cfg, doc_t *doc, value_t *list, value_t *context, char *error)
{
    if (!json_is(list, JSON_ARRAY) || list->count == 0)
        return fail(error, "obs terms must be a non-empty list");
    if (!optional(context) && !json_is(context, JSON_ARRAY))
        return fail(error, "obs context must be a list");
    size_t n_stacked = list->count, n_context = optional(context) ? 0 : context->count;
    cfg->terms = calloc(n_stacked + n_context, sizeof(*cfg->terms));
    if (!cfg->terms)
        return fail(error, "cannot allocate observation terms");
    cfg->n_terms = n_stacked + n_context;
    value_t *item = list + 1;
    for (size_t i = 0; i < cfg->n_terms; ++i, item = doc->values + item->next) {
        if (i == n_stacked)
            item = context + 1;
        bool in_context = i >= n_stacked;
        value_t *name = json_is(item, JSON_STRING) ? item : json_get(doc, item, "name");
        if (!json_is(name, JSON_STRING))
            return fail(error, "obs term %zu needs a name", i);
        size_t j = 0;
        while (j < OBS_TERM_COUNT && strcmp(name->string, POLICY_TERMS[j].name) != 0)
            ++j;
        if (j == OBS_TERM_COUNT)
            return fail(error, "unknown observation term %s", name->string);
        const obs_definition_t *def = POLICY_TERMS + j;
        obs_term_t *term = cfg->terms + i;
        term->kind = (obs_kind_t)j;
        term->source = def->width ? def->width : cfg->n_actions;
        term->context = in_context;
        term->start = cfg->n_frame + cfg->n_context;
        if ((def->needs & OBS_NEEDS_HEIGHT) && (cfg->needs & OBS_NEEDS_HEIGHT))
            return fail(error, "only one height_input term is allowed");
        if (!term_parameters(cfg, doc, item, term))
            return fail(error, "invalid parameters for obs term %s", name->string);
        if (!term_modifiers(doc, item, term))
            return fail(error, "obs term %s: select needs indices (0..%zu) or column names, clip [lo, hi], scale a "
                               "number or one per value", name->string, term->source - 1);
        if (j == OBS_LAST_WHEEL_HIP_FILTERED &&
            (cfg->n_actions < 4 || strcmp(ESP_ACTION_NAMES[cfg->joint[0]], "left_wheel") != 0 ||
             strcmp(ESP_ACTION_NAMES[cfg->joint[1]], "right_wheel") != 0 ||
             strcmp(ESP_ACTION_NAMES[cfg->joint[2]], "left_hip") != 0 ||
             strcmp(ESP_ACTION_NAMES[cfg->joint[3]], "right_hip") != 0))
            return fail(error, "last_wheel_hip_filtered needs actions starting left_wheel right_wheel left_hip right_hip");
        if (j == OBS_LAST_KNEE_FILTERED &&
            (cfg->n_actions < 6 || strcmp(ESP_ACTION_NAMES[cfg->joint[4]], "left_knee") != 0 ||
             strcmp(ESP_ACTION_NAMES[cfg->joint[5]], "right_knee") != 0))
            return fail(error, "last_knee_filtered needs actions 4 and 5 left_knee right_knee");
        if (in_context)
            cfg->n_context += term->width;
        else
            cfg->n_frame += term->width;
        cfg->needs |= def->needs;
    }
    cfg->n_values = cfg->n_frame + cfg->n_context;
    if (cfg->commands != ((cfg->needs & OBS_NEEDS_COMMAND) != 0))
        return fail(error, "commands and command-dependent observation terms must be used together");
    if (!cfg->filter && (cfg->needs & OBS_NEEDS_FILTER))
        return fail(error, "last_action_filtered requires an action filter");
    return 0;
}

static bool vector(doc_t *doc, value_t *v, double *out, size_t n)
{
    if (json_is(v, JSON_ARRAY) && v->count == 1 && json_is(v + 1, JSON_ARRAY))
        v += 1;
    if (!json_is(v, JSON_ARRAY) || v->count != n)
        return false;
    value_t *item = v + 1;
    for (size_t i = 0; i < n; ++i, item = doc->values + item->next) {
        if (item->type == JSON_NUMBER) {
            out[i] = item->number;
        } else if (item->type == JSON_BOOL) {
            out[i] = item->boolean;
        } else if (item->type == JSON_STRING) {
            char *end;
            out[i] = strtod(item->string, &end);
            if (end == item->string || !isfinite(out[i]))
                return false;
            while (isspace((unsigned char)*end))
                ++end;
            if (*end)
                return false;
        } else {
            return false;
        }
    }
    return true;
}

static int load_normalizer(policy_config_t *cfg, value_t *file, char *error)
{
    char path[PATH_MAX];
    if (file_relative(cfg->path, file, path) != 0)
        return fail(error, "obs normalizer file not found");
    json_doc_t normalizer;
    if (json_read(&normalizer, path, error, POLICY_ERROR_SIZE) != 0)
        return -1;
    value_t *mean = json_get(&normalizer, normalizer.values, "mean");
    value_t *div = json_get(&normalizer, normalizer.values, "divisor");
    if (!div)
        div = json_get(&normalizer, normalizer.values, "denominator");
    cfg->mean = calloc(cfg->n_obs, sizeof(double));
    cfg->divisor = calloc(cfg->n_obs, sizeof(double));
    bool valid = cfg->mean && cfg->divisor && vector(&normalizer, mean, cfg->mean, cfg->n_obs) &&
                 vector(&normalizer, div, cfg->divisor, cfg->n_obs);
    json_free(&normalizer);
    for (size_t i = 0; valid && i < cfg->n_obs; ++i)
        valid = cfg->divisor[i] > 0;
    return valid ? 0 : fail(error, "normalizer needs %zu finite means and positive divisors", cfg->n_obs);
}

static int observations(policy_config_t *cfg, doc_t *doc, value_t *obs, char *error)
{
    if (!keys(doc, obs, "terms context history frame_major newest_first normalizer pre_scale integrate_dt layout "
                        "odom_gate"))
        return fail(error, "invalid obs keys");
    if (terms(cfg, doc, json_get(doc, obs, "terms"), json_get(doc, obs, "context"), error) != 0)
        return -1;
    value_t *history = json_get(doc, obs, "history");
    value_t *major = json_get(doc, obs, "frame_major"), *newest = json_get(doc, obs, "newest_first");
    value_t *dt = json_get(doc, obs, "integrate_dt");
    if (history && (!is_number(history) || !history->integer || history->number < 1 ||
                    history->number > INT_MAX / sizeof(double) / cfg->n_frame))
        return fail(error, "obs history must be a positive integer of supported size");
    if ((major && !json_is(major, JSON_BOOL)) || (newest && !json_is(newest, JSON_BOOL)))
        return fail(error, "frame_major and newest_first must be booleans");
    if (dt && !json_string_is(dt, "fixed") && !json_string_is(dt, "measured"))
        return fail(error, "obs integrate_dt must be fixed or measured");
    cfg->history = history ? (size_t)history->number : 1;
    cfg->frame_major = major && major->boolean;
    cfg->newest_first = newest && newest->boolean;
    cfg->measured_dt = json_string_is(dt, "measured");
    cfg->n_obs = cfg->n_frame * cfg->history + cfg->n_context;
    value_t *pre = json_get(doc, obs, "pre_scale"), *norm = json_get(doc, obs, "normalizer");
    value_t *layout = json_get(doc, obs, "layout");
    if (!optional(layout)) {
        /* the terms of the 25-value RBR1 frame, then the knee pair: the slots policy_stack_init packs */
        static const obs_kind_t compact[] = {OBS_GYRO, OBS_GRAVITY_XY, OBS_JOINT_POS, OBS_JOINT_VEL, OBS_STOP_X,
                                             OBS_ODOM_V, OBS_YAW_ERROR, OBS_LAST_WHEEL_HIP_FILTERED, OBS_COMMAND,
                                             OBS_LAST_KNEE_FILTERED};
        const size_t n_compact = sizeof(compact) / sizeof(compact[0]);
        bool same = cfg->n_terms - (cfg->n_context ? 1 : 0) == n_compact;
        for (size_t i = 0; same && i < n_compact; ++i)
            same = cfg->terms[i].kind == compact[i] && !cfg->terms[i].custom;
        bool knee109 = json_string_is(layout, "knee109");
        if (!knee109 && !json_string_is(layout, "compact132"))
            return fail(error, "obs layout must be compact132, knee109 or absent");
        size_t history = knee109 ? 4 : 6;
        if (!same || cfg->n_frame != 27 || cfg->history != history || cfg->n_context > (knee109 ? 1 : 0) || !cfg->frame_major ||
            !cfg->newest_first || !optional(pre) || cfg->lqr ||
            (cfg->npu ? !optional(norm) : optional(norm) && !cfg->cpu))
            return fail(error, "obs layout %s needs the 25-value RBR1 frame terms then last_knee_filtered, "
                               "history %zu, frame_major, newest_first, a normalizer (null for npu_multi), no "
                               "pre_scale and no context (knee109: at most one value)", layout->string, history);
        cfg->layout = knee109 ? POLICY_LAYOUT_KNEE109 : POLICY_LAYOUT_COMPACT132;
        cfg->n_obs = knee109 ? 4 * 25 + 4 * 2 + 1 : 4 * 25 + 4 * 2 + 2 * 12;
    }
    value_t *gate = json_get(doc, obs, "odom_gate");
    if (!optional(gate)) {
        /* {"enable_max_tilt_deg": 10, "enable_rate_rad_s": 0.55, "enable_ticks": 35,
         *  "keep_max_tilt_deg": 18, "keep_rate_rad_s": 1.5, "slew_s": 0.25} */
        const char *names[] = {"enable_max_tilt_deg", "enable_rate_rad_s", "enable_ticks", "keep_max_tilt_deg",
                               "keep_rate_rad_s", "slew_s"};
        double v[6];
        bool valid = keys(doc, gate, "enable_max_tilt_deg enable_rate_rad_s enable_ticks keep_max_tilt_deg "
                                     "keep_rate_rad_s slew_s");
        for (size_t i = 0; valid && i < 6; ++i) {
            value_t *item = json_get(doc, gate, names[i]);
            valid = is_number(item) && item->number > 0 && (i != 2 || (item->integer && item->number < 1e6));
            if (valid)
                v[i] = item->number;
        }
        if (!valid || v[0] > v[3] || v[1] > v[4])
            return fail(error, "obs odom_gate needs positive %s, %s, integer %s, %s >= enable tilt, %s >= enable rate "
                               "and %s", names[0], names[1], names[2], names[3], names[4], names[5]);
        cfg->gate = (policy_odom_gate_t){true, v[0], v[1], v[3], v[4], v[5], (unsigned)v[2]};
        const obs_kind_t kinds[3] = {OBS_STOP_X, OBS_ODOM_V, OBS_YAW_ERROR};
        for (size_t k = 0; k < 3; ++k) {
            size_t t = 0;
            while (t < cfg->n_terms && (cfg->terms[t].kind != kinds[k] || cfg->terms[t].context))
                ++t;
            if (t == cfg->n_terms || cfg->terms[t].custom)
                return fail(error, "obs odom_gate needs the terms odom_x_since_stop, odom_v and yaw_error_sin_cos "
                                   "without select, clip or scale");
            cfg->odom_cols[k] = cfg->terms[t].start;
        }
        cfg->odom_cols[3] = cfg->odom_cols[2] + 1;
        if (!cfg->frame_major || cfg->pre_scale || !optional(pre))
            return fail(error, "obs odom_gate needs frame_major frames without pre_scale");
    }
    if (cfg->lqr && (cfg->history != 1 || cfg->n_context || !optional(pre) || !optional(norm)))
        return fail(error, "LQR requires one raw frame without context, scaling or normalization");
    for (size_t i = 0; cfg->lqr && i < cfg->n_terms; ++i)
        if (cfg->terms[i].custom)
            return fail(error, "LQR requires obs terms without select, clip or scale");
    if (cfg->n_context && !optional(pre))
        return fail(error, "obs pre_scale is not supported with obs context");
    if (!optional(pre)) {
        cfg->pre_scale = calloc(cfg->n_frame, sizeof(double));
        if (!cfg->pre_scale || !array_numbers(doc, pre, cfg->pre_scale, cfg->n_frame))
            return fail(error, "obs pre_scale needs %zu numbers", cfg->n_frame);
        for (size_t i = 0; i < cfg->n_frame; ++i)
            if (cfg->pre_scale[i] <= 0)
                return fail(error, "obs pre_scale values must be positive");
    }
    if (cfg->npu || (cfg->cpu && optional(norm))) {     /* raw inputs: the model has its own normalizer, or none */
        cfg->mean = calloc(cfg->n_obs, sizeof(double));
        cfg->divisor = calloc(cfg->n_obs, sizeof(double));
        if (!cfg->mean || !cfg->divisor)
            return fail(error, "cannot allocate the normalizer");
        for (size_t i = 0; i < cfg->n_obs; ++i)
            cfg->divisor[i] = 1;
        if (cfg->npu && !optional(norm))
            return fail(error, "npu_multi has its own normalizers: obs normalizer must be null");
        return 0;
    }
    return optional(norm) ? 0 : load_normalizer(cfg, norm, error);
}

static bool tensor_name(value_t *v, char out[64])
{
    return json_is(v, JSON_STRING) && v->string[0] && snprintf(out, 64, "%s", v->string) < 64;
}

/* policy.input, policy.output, policy.states: see policy_rknn.h */
static bool rknn_names(policy_config_t *cfg, doc_t *doc, value_t *policy)
{
    value_t *input = json_get(doc, policy, "input"), *output = json_get(doc, policy, "output");
    value_t *states = json_get(doc, policy, "states");
    if ((!optional(input) && !tensor_name(input, cfg->rknn_input)) ||
        (!optional(output) && !tensor_name(output, cfg->rknn_output)))
        return false;
    if (optional(states))
        return true;
    if (!json_is(states, JSON_ARRAY) || states->count > sizeof(cfg->rknn_states) / sizeof(*cfg->rknn_states))
        return false;
    for (size_t i = 0; i < states->count; ++i) {
        value_t *pair = json_at(doc, states, i);
        if (!json_is(pair, JSON_ARRAY) || pair->count != 2 || !tensor_name(json_at(doc, pair, 0), cfg->rknn_states[i][0]) ||
            !tensor_name(json_at(doc, pair, 1), cfg->rknn_states[i][1]))
            return false;
    }
    cfg->n_rknn_states = states->count;
    return true;
}

static int config(policy_config_t *cfg, doc_t *doc, char *error)
{
    value_t *top = doc->values;
    if (!keys(doc, top, "about rate_hz policy obs commands joint_zero default_pose actions action_clip "
                       "action_filter_hz action_filter_alpha gains"))
        return fail(error, "invalid top-level policy keys");
    value_t *about = json_get(doc, top, "about"), *rate = json_get(doc, top, "rate_hz");
    if (json_is(about, JSON_STRING))
        snprintf(cfg->about, sizeof(cfg->about), "%s", about->string);
    if (!is_number(rate) || rate->number <= 0 || !isfinite(1 / rate->number))
        return fail(error, "rate_hz must be positive");
    cfg->rate = rate->number;
    cfg->period = 1 / cfg->rate;

    value_t *policy = json_get(doc, top, "policy"), *type = json_get(doc, policy, "type");
    cfg->lqr = json_string_is(type, "lqr");
    cfg->cpu = json_string_is(type, "cpu");
    cfg->npu = json_string_is(type, "npu_multi");
    cfg->rknn = json_string_is(type, "rknn") || json_string_is(type, "npu_gru");    /* npu_gru: a former name */
    if (!cfg->lqr && !cfg->cpu && !cfg->npu && !cfg->rknn)
        return fail(error, "policy type must be rknn, cpu, npu_multi or lqr");
    if (!keys(doc, policy, cfg->rknn ? "type path input output states" :
                                       "type path alternate selector selector_min_pitch_deg"))
        return fail(error, "unknown key in policy (rknn: type path input output states; others: type path alternate "
                           "selector selector_min_pitch_deg)");
    if (cfg->rknn && !rknn_names(cfg, doc, policy))
        return fail(error, "policy input and output are tensor names, states [[\"input\", \"output\"], ...] (up to %zu)",
                    sizeof(cfg->rknn_states) / sizeof(*cfg->rknn_states));
    if (file_relative(cfg->path, json_get(doc, policy, "path"), cfg->model_path) != 0)
        return fail(error, "policy model file not found");
    value_t *alternate = json_get(doc, policy, "alternate"), *selector = json_get(doc, policy, "selector");
    value_t *min_pitch = json_get(doc, policy, "selector_min_pitch_deg");
    if (alternate || selector || min_pitch) {
        /* recovery20: a second actor and the selector that picks one of them on the first tick */
        if (!cfg->cpu || !alternate || !selector || !is_number(min_pitch) || min_pitch->number < 0 ||
            min_pitch->number >= 90)
            return fail(error, "policy alternate needs type cpu, a selector and selector_min_pitch_deg in [0, 90)");
        if (file_relative(cfg->path, alternate, cfg->alt_path) != 0 ||
            file_relative(cfg->path, selector, cfg->selector_path) != 0)
            return fail(error, "policy alternate or selector file not found");
        cfg->selector_min_pitch_deg = min_pitch->number;
    }

    value_t *zero = json_get(doc, top, "joint_zero");
    if (zero && !angle_pair(doc, zero, cfg->joint_zero, cfg->joint_zero + 1))
        return fail(error, "joint_zero requires hip and knee angles");
    double hip, knee;
    if (!angle_pair(doc, json_get(doc, top, "default_pose"), &hip, &knee))
        return fail(error, "default_pose requires hip and knee angles");
    cfg->pose[0] = cfg->pose[1] = hip + cfg->joint_zero[0];
    cfg->pose[2] = cfg->pose[3] = knee + cfg->joint_zero[1];
    if (!isfinite(cfg->pose[0]) || !isfinite(cfg->pose[2]))
        return fail(error, "default_pose plus joint_zero is out of range");

    value_t *commands = json_get(doc, top, "commands");
    cfg->commands = commands != NULL;
    /* commands: the model takes a velocity command. Its ranges are what it was trained for, not limits, and vx_slew /
     * wz_slew are not used: the limits are in config/limits.h */
    if (commands && (!keys(doc, commands, "vx_range wz_range vx_slew wz_slew") ||
                     !range(doc, json_get(doc, commands, "vx_range"), cfg->trained_vx) ||
                     !range(doc, json_get(doc, commands, "wz_range"), cfg->trained_wz)))
        return fail(error, "commands requires ordered vx_range and wz_range bounds");
    if (actions_and_gains(cfg, doc, top, error) != 0)
        return -1;
    return observations(cfg, doc, json_get(doc, top, "obs"), error);
}

int policy_config_load(policy_config_t *cfg, const char *path, char error[POLICY_ERROR_SIZE])
{
    *cfg = (policy_config_t){0};
    if (snprintf(cfg->path, sizeof(cfg->path), "%s", path) >= (int)sizeof(cfg->path))
        return fail(error, "policy path is too long");
    json_doc_t doc;
    if (json_read(&doc, path, error, POLICY_ERROR_SIZE) != 0)
        return -1;
    int result = config(cfg, &doc, error);
    json_free(&doc);
    if (result != 0)
        policy_config_free(cfg);
    return result;
}

void policy_config_free(policy_config_t *cfg)
{
    free(cfg->terms);
    free(cfg->pre_scale);
    free(cfg->mean);
    free(cfg->divisor);
    cfg->terms = NULL;
    cfg->pre_scale = cfg->mean = cfg->divisor = NULL;
}
