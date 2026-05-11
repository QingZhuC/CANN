// Host侧Tiling实现
#include <algorithm>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/erf_tiling.h"
#include "../op_kernel/tiling_key_erf.h"

namespace optiling {
    namespace {
        constexpr uint32_t kTileAlign = 32;
        constexpr uint32_t kBufferNum = 2;
        constexpr uint32_t kTempTensorCount = 2;
        constexpr uint32_t kMaxTileLength = 4096;

        inline uint32_t AlignDown(uint32_t value, uint32_t align) {
            return (align == 0) ? value : (value / align) * align;
        }
    }  // namespace

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        uint32_t num_cores_aiv = static_cast<uint32_t>(platform.GetCoreNumAiv());
        uint64_t ub_size;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);

        const gert::Tensor *tensor_x = context->GetRequiredInputTensor(0);
        if (tensor_x == nullptr) {
            return ge::GRAPH_FAILED;
        }

        ge::DataType dtype_x = tensor_x->GetDataType();
        uint32_t dtype_size_x = static_cast<uint32_t>(ge::GetSizeByDataType(dtype_x));
        uint32_t length_x = static_cast<uint32_t>(tensor_x->GetShapeSize());

        uint32_t DT_X = static_cast<uint32_t>(dtype_x);
        ASCENDC_TPL_SEL_PARAM(context, DT_X);

        ErfTilingData *tiling = context->GetTilingData<ErfTilingData>();
        if (tiling == nullptr) {
            return ge::GRAPH_FAILED;
        }

        constexpr uint32_t total_buffer_count = kBufferNum * 2 + kTempTensorCount;
        uint64_t usable_ub = ub_size * 8 / 10;
        uint64_t ub_tile = dtype_size_x == 0 ? 0 : usable_ub / (static_cast<uint64_t>(dtype_size_x) * total_buffer_count);
        uint32_t tile_length = static_cast<uint32_t>(std::min<uint64_t>(ub_tile, kMaxTileLength));
        tile_length = AlignDown(tile_length, kTileAlign);
        if (tile_length == 0) {
            tile_length = std::min<uint32_t>(length_x == 0 ? 1U : length_x, kTileAlign);
        }
        if (length_x != 0) {
            tile_length = std::min(tile_length, length_x);
        }

        tiling->total_length = length_x;
        tiling->tile_length = tile_length;

        uint32_t used_cores = std::min(num_cores_aiv, length_x == 0 ? 1U : length_x);
        context->SetBlockDim(used_cores == 0 ? 1U : used_cores);

        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const gert::Shape *input_shape = context->GetRequiredInputShape(0);
        gert::Shape *output_shape = context->GetOutputShape(0);
        if (input_shape == nullptr || output_shape == nullptr) {
            return GRAPH_FAILED;
        }
        *output_shape = *input_shape;
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        if (context->SetOutputDataType(0, context->GetRequiredInputDataType(0)) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class Erf : public OpDef {
    public:
        explicit Erf(const char *name) : OpDef(name) {
            this->Input("x")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
            this->Output("y")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(Erf);
}  // namespace ops
