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
