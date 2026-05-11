// Kernel侧核函数实现
#include "kernel_operator.h"

#include "erf_tiling.h"
#include "tiling_key_erf.h"

using namespace AscendC;

namespace {
constexpr uint32_t BUFFER_NUM = 2;

constexpr float kClampMin = -3.92f;
constexpr float kClampMax = 3.92f;

constexpr float kP0 = 0.053443748819f;
constexpr float kP1 = 7.5517016694f;
constexpr float kP2 = 101.62808918f;
constexpr float kP3 = 1393.8061484f;
constexpr float kP4 = 5063.7915060f;
constexpr float kP5 = 29638.38468f;

constexpr float kQ0 = 1.0f;
constexpr float kQ1 = 31.212858877f;
constexpr float kQ2 = 398.56963806f;
constexpr float kQ3 = 3023.1248150f;
constexpr float kQ4 = 13243.365831f;
constexpr float kQ5 = 26672.24157f;

__aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t divisor) {
    return (divisor == 0) ? 0 : ((value + divisor - 1) / divisor);
}
}  // namespace

template <class DT_X>
class KernelErf {
public:
    __aicore__ inline KernelErf() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ErfTilingData &tilingData) {
        if (tilingData.total_length == 0 || tilingData.block_length == 0) {
            return;
        }

        uint32_t blockIdx = AscendC::GetBlockIdx();
        blockOffset_ = blockIdx * tilingData.block_length;
        if (blockOffset_ >= tilingData.total_length) {
            return;
        }

        uint32_t remaining = tilingData.total_length - blockOffset_;
        blockLength_ = (remaining < tilingData.block_length) ? remaining : tilingData.block_length;
        tileLength_ = tilingData.tile_length;
        if (tileLength_ == 0 || tileLength_ > blockLength_) {
            tileLength_ = blockLength_;
        }

        if (blockLength_ == tilingData.block_length && tilingData.tile_num != 0) {
            loopCount_ = tilingData.tile_num;
            tailLength_ = tilingData.tail_length;
        } else {
            loopCount_ = CeilDiv(blockLength_, tileLength_);
            tailLength_ = blockLength_ % tileLength_;
        }
        if (loopCount_ != 0 && tailLength_ == 0) {
            tailLength_ = tileLength_;
        }

        xGm_.SetGlobalBuffer((__gm__ DT_X *)x + blockOffset_, blockLength_);
        yGm_.SetGlobalBuffer((__gm__ DT_X *)y + blockOffset_, blockLength_);

        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(squareBuf_, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(tempBuf_, tileLength_ * sizeof(DT_X));
    }
    __aicore__ inline void Process() {
        if (blockLength_ == 0) {
            return;
        }

        for (uint32_t i = 0; i < loopCount_; ++i) {
            uint32_t offset = i * tileLength_;
            uint32_t count = (i + 1U == loopCount_) ? tailLength_ : tileLength_;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }
private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count) {
        LocalTensor<DT_X> xLocal = inQueueX_.AllocTensor<DT_X>();
        DataCopy(xLocal, xGm_[offset], count);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t count) {
        LocalTensor<DT_X> xLocal = inQueueX_.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outQueueY_.AllocTensor<DT_X>();
        LocalTensor<DT_X> squareLocal = squareBuf_.Get<DT_X>();
        LocalTensor<DT_X> tempLocal = tempBuf_.Get<DT_X>();

        Maxs(xLocal, xLocal, static_cast<DT_X>(kClampMin), count);
        Mins(xLocal, xLocal, static_cast<DT_X>(kClampMax), count);
        Mul(squareLocal, xLocal, xLocal, count);

        Duplicate(yLocal, static_cast<DT_X>(kP5), count);
        Mul(yLocal, yLocal, squareLocal, count);
        Adds(yLocal, yLocal, static_cast<DT_X>(kP4), count);
        Mul(yLocal, yLocal, squareLocal, count);
        Adds(yLocal, yLocal, static_cast<DT_X>(kP3), count);
        Mul(yLocal, yLocal, squareLocal, count);
        Adds(yLocal, yLocal, static_cast<DT_X>(kP2), count);
        Mul(yLocal, yLocal, squareLocal, count);
        Adds(yLocal, yLocal, static_cast<DT_X>(kP1), count);
        Mul(yLocal, yLocal, squareLocal, count);
        Adds(yLocal, yLocal, static_cast<DT_X>(kP0), count);

        Duplicate(tempLocal, static_cast<DT_X>(kQ5), count);
        Mul(tempLocal, tempLocal, squareLocal, count);
        Adds(tempLocal, tempLocal, static_cast<DT_X>(kQ4), count);
        Mul(tempLocal, tempLocal, squareLocal, count);
        Adds(tempLocal, tempLocal, static_cast<DT_X>(kQ3), count);
        Mul(tempLocal, tempLocal, squareLocal, count);
        Adds(tempLocal, tempLocal, static_cast<DT_X>(kQ2), count);
        Mul(tempLocal, tempLocal, squareLocal, count);
        Adds(tempLocal, tempLocal, static_cast<DT_X>(kQ1), count);
        Mul(tempLocal, tempLocal, squareLocal, count);
        Adds(tempLocal, tempLocal, static_cast<DT_X>(kQ0), count);

        Div(squareLocal, yLocal, tempLocal, count);
        Mul(yLocal, squareLocal, xLocal, count);

        outQueueY_.EnQue<DT_X>(yLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count) {
        LocalTensor<DT_X> yLocal = outQueueY_.DeQue<DT_X>();
        DataCopy(yGm_[offset], yLocal, count);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> squareBuf_;
    TBuf<TPosition::VECCALC> tempBuf_;
    GlobalTensor<DT_X> xGm_;
    GlobalTensor<DT_X> yGm_;
    uint32_t blockOffset_ = 0;
    uint32_t blockLength_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t loopCount_ = 0;
    uint32_t tailLength_ = 0;

};

template <typename DT_X>
__global__ __aicore__ void erf(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    REGISTER_TILING_DEFAULT(ErfTilingData);
    GET_TILING_DATA_WITH_STRUCT(ErfTilingData, tiling_data, tiling);
    KernelErf<DT_X> op;
    op.Init(x, y, tiling_data);
    op.Process();
}
