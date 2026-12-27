/*
 * Thin C bridge around the ascii-tetris engine (ascii-tetris/at.c).
 *
 * The game keeps its rules in static functions and a plain-old-data Game
 * struct.  Including at.c in this translation unit lets us call that engine
 * directly from Python (through ctypes) for fast training, without modifying
 * the submodule.  The terminal front end remains the reference for rendering
 * and for evaluation through a real pseudo-terminal.
 */

#define main atbot_unused_main
#include "../../ascii-tetris/at.c"
#undef main

#include <stdlib.h>
#include <math.h>

typedef struct {
    unsigned char board[TOTAL_H][BOARD_W];
    int cur_type;
    int cur_rot;
    int cur_x;
    int cur_y;
    int ghost_y;
    int hold_type;
    int can_hold;
    int next[QUEUE_LEN];
    int score;
    int lines;
    int level;
    int start_level;
    int pieces;
    int combo;
    int state;
} AtState;

static int atbot_ready = 0;

static void atbot_init_once(void)
{
    if (!atbot_ready) {
        pieces_init();
        atbot_ready = 1;
    }
}

void *atbot_new(unsigned long seed, int level)
{
    Game *g;

    atbot_init_once();
    g = (Game *)malloc(sizeof(Game));
    if (g != NULL) {
        game_start(g, seed, level);
    }
    return g;
}

void atbot_free(void *ptr)
{
    free(ptr);
}

void atbot_reset(void *ptr, unsigned long seed, int level)
{
    atbot_init_once();
    game_start((Game *)ptr, seed, level);
}

void atbot_get_state(const void *ptr, AtState *out)
{
    const Game *g;
    int i;

    g = (const Game *)ptr;
    memcpy(out->board, g->board, sizeof out->board);
    out->cur_type = g->cur_type;
    out->cur_rot = g->cur_rot;
    out->cur_x = g->cur_x;
    out->cur_y = g->cur_y;
    out->ghost_y = game_ghost_y(g);
    out->hold_type = g->hold_type;
    out->can_hold = g->can_hold;
    for (i = 0; i < QUEUE_LEN; i++) {
        out->next[i] = g->next[i];
    }
    out->score = g->score;
    out->lines = g->lines;
    out->level = g->level;
    out->start_level = g->start_level;
    out->pieces = g->pieces;
    out->combo = g->combo;
    out->state = (int)g->state;
}

int atbot_move(void *ptr, int dx)
{
    return game_move((Game *)ptr, dx);
}

int atbot_rotate(void *ptr, int dir)
{
    return game_rotate((Game *)ptr, dir);
}

int atbot_soft_drop(void *ptr)
{
    return game_soft_drop((Game *)ptr);
}

int atbot_hard_drop(void *ptr)
{
    return game_hard_drop((Game *)ptr);
}

int atbot_hold(void *ptr)
{
    return game_hold((Game *)ptr);
}

int atbot_update(void *ptr, int delta_ms)
{
    return game_update((Game *)ptr, delta_ms);
}

int atbot_shape_cell(int type, int rot, int row, int col)
{
    atbot_init_once();
    return shape_cell(type, rot, row, col);
}

/*
 * Feature extraction for a 22-row post-clear board.  rows[r] is a 10-bit
 * occupancy mask (bit c = column c).  The 30 output values must match
 * FEATURE_NAMES in features.py.
 */
void atbot_features(const unsigned short *rows, int lines, int eroded,
                    float landing_height, float *out)
{
    int c;
    int r;
    int bit;
    int occ;
    int top;
    int holes_c;
    int heights[BOARD_W];
    int agg_height;
    int max_height;
    int min_height;
    int bumpiness;
    int holes;
    int hole_sq;
    int rows_ge9;
    int rows_ge8;
    int row_trans;
    int row_fill_sum;
    int row_fill_max;
    int col_trans;
    int wells;
    int runs[BOARD_W];
    int top4;
    int bottom;
    int fill;
    int row;
    float mean_h;
    float var_h;

    agg_height = 0;
    max_height = 0;
    min_height = TOTAL_H;
    holes = 0;
    hole_sq = 0;
    for (c = 0; c < BOARD_W; c++) {
        bit = 1 << c;
        occ = 0;
        top = TOTAL_H;
        for (r = 0; r < TOTAL_H; r++) {
            if (rows[r] & bit) {
                occ++;
                if (top == TOTAL_H) {
                    top = r;
                }
            }
        }
        if (occ == 0) {
            heights[c] = 0;
        } else {
            heights[c] = TOTAL_H - top;
            holes_c = TOTAL_H - top - occ;
            holes += holes_c;
            hole_sq += holes_c * holes_c;
        }
        agg_height += heights[c];
        if (heights[c] > max_height) {
            max_height = heights[c];
        }
        if (heights[c] < min_height) {
            min_height = heights[c];
        }
    }
    bumpiness = 0;
    for (c = 0; c + 1 < BOARD_W; c++) {
        bumpiness += heights[c] > heights[c + 1] ? heights[c] - heights[c + 1]
                                                  : heights[c + 1] - heights[c];
    }
    mean_h = (float)agg_height / (float)BOARD_W;
    var_h = 0.0f;
    for (c = 0; c < BOARD_W; c++) {
        float d = (float)heights[c] - mean_h;
        var_h += d * d;
    }
    var_h /= (float)BOARD_W;

    rows_ge9 = 0;
    rows_ge8 = 0;
    row_trans = 0;
    row_fill_sum = 0;
    row_fill_max = 0;
    for (r = 0; r < TOTAL_H; r++) {
        row = rows[r] & 0x3FF;
        fill = 0;
        for (c = 0; c < BOARD_W; c++) {
            if (row & (1 << c)) {
                fill++;
            }
        }
        row_fill_sum += fill;
        if (fill > row_fill_max) {
            row_fill_max = fill;
        }
        if (fill >= 9) {
            rows_ge9++;
        }
        if (fill >= 8) {
            rows_ge8++;
        }
        {
            int v = (row ^ (row >> 1)) & 0x1FF;
            int cnt = 0;
            while (v) {
                v &= v - 1;
                cnt++;
            }
            row_trans += cnt;
        }
        row_trans += (1 - (row & 1)) + (1 - ((row >> 9) & 1));
    }

    col_trans = 0;
    for (c = 0; c < BOARD_W; c++) {
        bit = 1 << c;
        for (r = 0; r + 1 < TOTAL_H; r++) {
            if ((rows[r] & bit) != (rows[r + 1] & bit)) {
                col_trans++;
            }
        }
    }
    for (c = 0; c < BOARD_W; c++) {
        bit = 1 << c;
        if (rows[0] & bit) {
            col_trans++;
        }
        if (!(rows[TOTAL_H - 1] & bit)) {
            col_trans++;
        }
    }

    wells = 0;
    for (c = 0; c < BOARD_W; c++) {
        runs[c] = 0;
    }
    for (r = 0; r < TOTAL_H; r++) {
        row = rows[r] & 0x3FF;
        for (c = 0; c < BOARD_W; c++) {
            int left_occ;
            int right_occ;
            left_occ = (c == 0) ? 1 : ((row >> (c - 1)) & 1);
            right_occ = (c == BOARD_W - 1) ? 1 : ((row >> (c + 1)) & 1);
            if (!((row >> c) & 1) && left_occ && right_occ) {
                runs[c]++;
                wells += runs[c];
            } else {
                runs[c] = 0;
            }
        }
    }

    top4 = 0;
    for (r = 0; r < 4; r++) {
        for (c = 0; c < BOARD_W; c++) {
            if (rows[r] & (1 << c)) {
                top4++;
            }
        }
    }
    bottom = 0;
    for (r = TOTAL_H - 4; r < TOTAL_H; r++) {
        for (c = 0; c < BOARD_W; c++) {
            if (rows[r] & (1 << c)) {
                bottom++;
            }
        }
    }

    out[0] = (float)lines / 4.0f;
    out[1] = (float)eroded / 4.0f;
    out[2] = landing_height / 22.0f;
    out[3] = (float)agg_height / 220.0f;
    out[4] = (float)bumpiness / 70.0f;
    out[5] = (float)max_height / 22.0f;
    out[6] = (float)min_height / 22.0f;
    out[7] = (float)holes / 50.0f;
    out[8] = (float)row_trans / 100.0f;
    out[9] = (float)col_trans / 100.0f;
    out[10] = (float)wells / 50.0f;
    out[11] = (float)rows_ge9 / 22.0f;
    out[12] = (float)rows_ge8 / 22.0f;
    out[13] = (float)top4 / 40.0f;
    out[14] = (float)hole_sq / 150.0f;
    out[15] = sqrtf(var_h) / 10.0f;
    out[16] = (float)(lines * lines) / 16.0f;
    for (c = 0; c < BOARD_W; c++) {
        out[17 + c] = (float)heights[c] / 22.0f;
    }
    out[27] = (float)row_fill_sum / 220.0f;
    out[28] = (float)row_fill_max / 10.0f;
    out[29] = (float)bottom / 40.0f;
}

void atbot_features_batch(const unsigned short *rows_batch, int n,
                          const int *lines, const int *eroded,
                          const float *landing, float *out)
{
    int i;

    for (i = 0; i < n; i++) {
        atbot_features(rows_batch + i * TOTAL_H, lines[i], eroded[i],
                       landing[i], out + i * 30);
    }
}
