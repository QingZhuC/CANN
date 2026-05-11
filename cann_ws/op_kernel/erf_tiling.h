// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct ErfTilingData {
    uint32_t total_length;
    uint32_t block_length;
    uint32_t tile_length;
    uint32_t aligned_tile_length;
    uint32_t tile_num;
    uint32_t tail_length;
};
