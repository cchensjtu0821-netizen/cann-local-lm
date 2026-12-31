// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
 */
#ifndef FRAMEWORK_TENSOR_ND_TENSOR_BUFFER_H
#define FRAMEWORK_TENSOR_ND_TENSOR_BUFFER_H

#include <utility>
#include <vector>
#include <functional>
#include <memory>

#include "buffer.h"
#include "types.h"

// 未使用：全仓零引用（上游 opaque C 类型保真预留）。
#ifdef __cplusplus
extern "C" {
#endif

struct HIAI_NDTensorBuffer;

#ifdef __cplusplus
}
#endif

namespace hiai {
class INDTensorBuffer : public IBuffer {
public:
    virtual const NDTensorDesc& GetTensorDesc() const = 0;

    virtual void SetCacheStatus(uint8_t status) = 0;

    virtual uint8_t GetCacheStatus() = 0;
};

// Explicit ownership helpers for device-resident KV. Caller must return ownership
// before CPU writes; CPU output reads require synchronization after device execution.
Status PrepareDeviceResidentKv(const std::shared_ptr<INDTensorBuffer>& tensor);
Status SyncTensorForCpuRead(const std::shared_ptr<INDTensorBuffer>& tensor);
Status InvalidateTensorForCpuRead(const std::shared_ptr<INDTensorBuffer>& tensor);
Status InvalidateTensorRangeForCpuRead(const std::shared_ptr<INDTensorBuffer>& tensor, size_t offset, size_t bytes);
bool IsResidentTensorSyncActive();

struct BlobDmaBufHandle {
    int fd = -1;
    size_t bytes = 0;
    std::shared_ptr<void> owner;
};
using BlobDmaBufAllocFn = std::function<bool(size_t bytes, BlobDmaBufHandle* out)>;

// Optional test/diagnostic override for the BLOB DMA-BUF allocator (null restores default OHOS dlopen path).
void SetBlobDmaBufAllocatorForTest(BlobDmaBufAllocFn fn);
bool IsBlobDmaBufBacked(const std::shared_ptr<INDTensorBuffer>& tensor);
std::shared_ptr<INDTensorBuffer> CreateAliasedNDTensorBuffer(const NDTensorDesc& viewDesc,
                                                             const std::shared_ptr<INDTensorBuffer>& backing,
                                                             size_t offset = 0);
bool TensorsShareBacking(const std::shared_ptr<INDTensorBuffer>& a, const std::shared_ptr<INDTensorBuffer>& b);
std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc& tensorDesc);
std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc& tensorDesc, const void* data,
                                                      size_t dataSize);
std::shared_ptr<INDTensorBuffer> CreateNDTensorBufferNoCopy(const NDTensorDesc& tensorDesc, const void* data,
                                                            size_t dataSize);
// 未使用：零调用方（NativeHandle 共享内存通路预留，定义在 nd_tensor_buffer_factory.cpp）。
std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc& tensorDesc, const NativeHandle& handle);
std::shared_ptr<INDTensorBuffer> CreateKVCacheBuffer(const NDTensorDesc& tensorDesc, size_t kvCacheNum,
                                                     size_t tileSize);
uint32_t ResizeKVCacheBuffer(const std::shared_ptr<INDTensorBuffer>& tensor, size_t size);
void CommitTensorHostWrites(INDTensorBuffer& buffer);
} // namespace hiai
#endif // FRAMEWORK_BUFFER_ND_TENSOR_BUFFER_H
