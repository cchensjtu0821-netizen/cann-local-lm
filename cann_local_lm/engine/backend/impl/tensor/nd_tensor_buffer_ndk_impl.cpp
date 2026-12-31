// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/**
 * Copyright 2024-2024 Huawei Technologies Co., Ltd
 */
#include "nd_tensor_buffer_ndk_impl.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <limits>
#include <mutex>
#include <string_view>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#if defined(__OHOS__)
#include <native_buffer/native_buffer.h>
#include <native_window/buffer_handle.h>
#include <native_window/external_window.h>
#endif
#include "infra/assertion.h"
#include "infra/securestl.h"
#include "securec.h"
#include "infra/log.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_tensor.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_align.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_nncore.h"
namespace hiai {

namespace {
Status SyncOwnership(const std::shared_ptr<INDTensorBuffer>& tensor, uint64_t flags)
{
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    if (!impl) {
        return INVALID_PARAM;
    }
    int fd = -1;
    if (HIAI_NDK_NNTensor_GetFd(impl->GetNNTensor(), &fd) != SUCCESS || fd < 0) {
        return FAILURE;
    }
    struct dma_buf_sync sync {
        flags
    };
    return ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0 ? SUCCESS : FAILURE;
}
} // namespace
Status PrepareDeviceResidentKv(const std::shared_ptr<INDTensorBuffer>& tensor)
{
    if (!tensor) {
        return INVALID_PARAM;
    }
    if (tensor->GetCacheStatus() == 2) {
        return SUCCESS;
    }
    auto status = SyncOwnership(tensor, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    if (status != SUCCESS) {
        return status;
    }
    tensor->SetCacheStatus(2);
    return tensor->GetCacheStatus() == 2 ? SUCCESS : FAILURE;
}
Status SyncTensorForCpuRead(const std::shared_ptr<INDTensorBuffer>& tensor)
{
    return SyncOwnership(tensor, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
}

Status InvalidateTensorForCpuRead(const std::shared_ptr<INDTensorBuffer>& tensor)
{
    if (!tensor) {
        return INVALID_PARAM;
    }
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    if (!impl) {
        return SUCCESS;
    }
    const int fd = impl->GetResidentFd();
    if (fd < 0) {
        return SUCCESS;
    }
    static bool logged_once = false;
    if (InvalidateTensorCache(fd) == 0) {
        if (!logged_once) {
            logged_once = true;
            CANN_LLM_LOGI("tensor.cache_sync: invalidated NPU->CPU cache via HIAI DMA helper (fd=%d)", fd);
        }
        return SUCCESS;
    }
    struct dma_buf_sync sync {
        DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ
    };
    const bool ok = (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0);
    if (!logged_once) {
        logged_once = true;
        CANN_LLM_LOGI("tensor.cache_sync: DMA_BUF_IOCTL_SYNC cpu-read invalidate fd=%d ok=%d", fd, ok ? 1 : 0);
    }
    return ok ? SUCCESS : FAILURE;
}

Status InvalidateTensorRangeForCpuRead(const std::shared_ptr<INDTensorBuffer>& tensor, size_t offset, size_t bytes)
{
    if (!tensor) {
        return INVALID_PARAM;
    }
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    if (!impl) {
        return SUCCESS;
    }
    const size_t total = impl->GetSize();
    if (bytes == 0u || offset >= total) {
        return SUCCESS;
    }
    const size_t clamped = std::min(bytes, total - offset);
    void* base = impl->GetData();
    const int fd = impl->GetResidentFd();
    if (base != nullptr && InvalidateTensorCacheRange(static_cast<uint8_t*>(base) + offset, clamped, fd) == 0) {
        return SUCCESS;
    }
    if (fd < 0) {
        return SUCCESS;
    }
    struct dma_buf_sync sync {
        DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ
    };
    return ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0 ? SUCCESS : FAILURE;
}

bool IsResidentTensorSyncActive() { return ResidentTensorSyncActive(); }

NDTensorBufferNDKImpl::NDTensorBufferNDKImpl(NN_Tensor* nnTensor) : nnTensor_(nnTensor) {}

NDTensorBufferNDKImpl::NDTensorBufferNDKImpl(NN_Tensor* nnTensor, const NDTensorDesc& desc)
    : desc_(desc), nnTensor_(nnTensor)
{}

NDTensorBufferNDKImpl::NDTensorBufferNDKImpl(NN_Tensor* nnTensor, const NDTensorDesc& desc,
                                             std::shared_ptr<void> backingOwner, bool blobBacked,
                                             const void* backingRoot)
    : desc_(desc),
      nnTensor_(nnTensor),
      backingOwner_(std::move(backingOwner)),
      backingRoot_(backingRoot),
      blobBacked_(blobBacked && backingOwner_ != nullptr)
{}

NDTensorBufferNDKImpl::~NDTensorBufferNDKImpl()
{
    if (nnTensor_ != nullptr) {
        HIAI_NDK_NNTensor_Destroy(&nnTensor_);
    }
    // Destroy external DMA-BUF backing (OH_NativeWindowBuffer / OH_NativeBuffer) strictly AFTER NN_Tensor.
    backingOwner_.reset();
}

NN_Tensor* NDTensorBufferNDKImpl::GetNNTensor() { return nnTensor_; }

int NDTensorBufferNDKImpl::GetResidentFd()
{
    if (residentFd_ < 0 && nnTensor_ != nullptr) {
        int fd = -1;
        if (HIAI_NDK_NNTensor_GetFd(nnTensor_, &fd) == SUCCESS) {
            residentFd_ = fd;
        }
    }
    return residentFd_;
}

bool NDTensorBufferNDKImpl::FlushHostWrites()
{
    if (!hostAccessed_) {
        return true;
    }
    const int fd = GetResidentFd();
    if (fd < 0 || FlushTensorCache(fd) != 0) {
        return false;
    }
    hostAccessed_ = false;
    return true;
}

void CommitTensorHostWrites(INDTensorBuffer& buffer)
{
    if (ResidentTensorSyncEnabled()) {
        auto* tensor = dynamic_cast<NDTensorBufferNDKImpl*>(&buffer);
        if (tensor != nullptr) {
            // A failed eager flush leaves the buffer dirty for the executor.
            static_cast<void>(tensor->FlushHostWrites());
        }
    }
}

bool NDTensorBufferNDKImpl::SyncDeviceWrites()
{
    if (!pendingInvalidate_) {
        return true;
    }
    if (InvalidateTensorCache(residentFd_) != 0) {
        CANN_LLM_LOGE("could not invalidate resident tensor DMA cache");
        return false;
    }
    pendingInvalidate_ = false;
    return true;
}

Status NDTensorBufferNDKImpl::ResizeKVCache(size_t size)
{
    if (!SyncDeviceWrites()) {
        return FAILURE;
    }
    // Resizing can replace the DMA allocation associated with this tensor.
    residentFd_ = -1;
    cachedDataPtr_ = nullptr;
    hasCachedSize_ = false;
    cachedSize_ = 0;
    cachedCacheStatus_ = -1;
    hostAccessed_ = true;
    return HIAI_NDK_HiAITensor_ResizeKVCache(nnTensor_, size);
}

void* NDTensorBufferNDKImpl::GetData()
{
    if (nnTensor_ == nullptr || !SyncDeviceWrites()) {
        return nullptr;
    }
    if (cachedDataPtr_ == nullptr) {
        cachedDataPtr_ = HIAI_NDK_NNTensor_GetDataBuffer(nnTensor_);
    }
    void* data = cachedDataPtr_;
    if (data != nullptr && ResidentTensorSyncEnabled()) {
        hostAccessed_ = true;
    }
    return data;
}

void NDTensorBufferNDKImpl::SetCacheStatus(uint8_t status)
{
    if (status == 4u && cachedCacheStatus_ == 4) {
        return;
    }
    // Always invalidate cached status so the next GetCacheStatus() confirms the real driver state.
    cachedCacheStatus_ = -1;
    static_cast<void>(HIAI_NDK_HiAITensor_SetCacheStatus(nnTensor_, status));
}

uint8_t NDTensorBufferNDKImpl::GetCacheStatus()
{
    // HIAI_CACHE_STATUS_NOP (4) is sticky across Run calls until explicit SetCacheStatus(0) or ResizeKVCache.
    if (cachedCacheStatus_ == 4) {
        return 4u;
    }
    uint8_t cacheStatus = 0;
    if (!(HIAI_NDK_HiAITensor_GetCacheStatus(nnTensor_, &cacheStatus) == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return %s.",
                      "HIAI_NDK_HiAITensor_GetCacheStatus(nnTensor_, &cacheStatus) == SUCCESS", "0");
        return 0;
    }
    if (cacheStatus == 4u) {
        cachedCacheStatus_ = 4;
    }
    return cacheStatus;
}

size_t NDTensorBufferNDKImpl::GetSize() const
{
    if (nnTensor_ == nullptr) {
        return 0;
    }
    if (hasCachedSize_) {
        return cachedSize_;
    }

    size_t size = 0;
    if (!(HIAI_NDK_NNTensor_GetSize(nnTensor_, &size) == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return %s.", "HIAI_NDK_NNTensor_GetSize(nnTensor_, &size) == SUCCESS", "0");
        return 0;
    }
    cachedSize_ = size;
    hasCachedSize_ = true;
    return size;
}

namespace {
std::shared_ptr<NN_TensorDesc> Convert2NNTensorDesc(const NDTensorDesc& tensorDesc)
{
    if (tensorDesc.dims.empty()) {
        return nullptr;
    }

    std::shared_ptr<NN_TensorDesc> nnTensorDesc(HIAI_NDK_NNTensorDesc_Create(),
                                                [](NN_TensorDesc* p) { HIAI_NDK_NNTensorDesc_Destroy(&p); });
    if ((nnTensorDesc) == nullptr) {
        CANN_LLM_LOGE("nnTensorDescnull, return FAIL.");
        return nullptr;
    }

    if (const hiai::Status callStatus = HIAI_NDK_NNTensorDesc_SetShape(nnTensorDesc.get(), tensorDesc.dims.data(),
                                                                       tensorDesc.dims.size());
        callStatus != hiai::SUCCESS) {
        return nullptr;
    }

    if (!(tensorDesc.dataType <= DataType::UINT32)) {
        CANN_LLM_LOGE("%s is false, return %s.", "tensorDesc.dataType <= DataType::UINT32", "nullptr");
        return nullptr;
    }
    OH_NN_DataType dataType = HIAIAlign::ConvertHIAIDataTypeToNN(static_cast<HIAI_DataType>(tensorDesc.dataType));
    if (const hiai::Status callStatus = HIAI_NDK_NNTensorDesc_SetDataType(nnTensorDesc.get(), dataType);
        callStatus != hiai::SUCCESS) {
        return nullptr;
    }

    if (!(tensorDesc.format != Format::RESERVED)) {
        CANN_LLM_LOGE("%s is false, return %s.", "tensorDesc.format != Format::RESERVED", "nullptr");
        return nullptr;
    }
    OH_NN_Format format = HIAIAlign::ConvertHIAIFormatToNN(static_cast<HIAI_Format>(tensorDesc.format));
    if (const hiai::Status callStatus = HIAI_NDK_NNTensorDesc_SetFormat(nnTensorDesc.get(), format);
        callStatus != hiai::SUCCESS) {
        return nullptr;
    }

    return nnTensorDesc;
}
} // namespace

std::shared_ptr<INDTensorBuffer> CreateKVCacheBufferFromNDK(const NDTensorDesc& tensorDesc, size_t kvCacheNum,
                                                            size_t tileSize)
{
    auto nnTensorDesc = Convert2NNTensorDesc(tensorDesc);
    if ((nnTensorDesc) == nullptr) {
        CANN_LLM_LOGE("nnTensorDescnull, return FAIL.");
        return nullptr;
    }
    NN_Tensor* nnTensor = HIAI_NDK_HiAITensor_CreateKVCache(nnTensorDesc.get(), kvCacheNum, tileSize);
    if ((nnTensor) == nullptr) {
        CANN_LLM_LOGE("nnTensornull, return FAIL.");
        return nullptr;
    }
    return make_shared_nothrow<NDTensorBufferNDKImpl>(nnTensor, tensorDesc);
}

Status ResizeKVCacheBufferFromNDK(const std::shared_ptr<INDTensorBuffer>& tensor, size_t size)
{
    if ((tensor) == nullptr) {
        CANN_LLM_LOGE("tensornull, return FAIL.");
        return hiai::FAILURE;
    }
    auto tensorImpl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    if ((tensorImpl) == nullptr) {
        CANN_LLM_LOGE("tensorImplnull, return FAIL.");
        return hiai::FAILURE;
    }
    return tensorImpl->ResizeKVCache(size);
}

namespace {

constexpr size_t kDefaultBlobThresholdBytes = 64ULL * 1024ULL * 1024ULL;

std::mutex gBlobHookMtx;
BlobDmaBufAllocFn gBlobHookFn;

size_t ElementByteSize(DataType dt) noexcept
{
    switch (dt) {
        case DataType::BOOL:
        case DataType::INT8:
        case DataType::UINT8:
            return 1u;
        case DataType::INT16:
        case DataType::FLOAT16:
            return 2u;
        case DataType::INT32:
        case DataType::UINT32:
        case DataType::FLOAT32:
            return 4u;
        case DataType::INT64:
        case DataType::DOUBLE:
            return 8u;
        default:
            return 0u;
    }
}

size_t ComputeTensorByteSize(const NDTensorDesc& desc) noexcept
{
    const size_t elemBytes = ElementByteSize(desc.dataType);
    if (desc.dims.empty() || elemBytes == 0u) {
        return 0u;
    }
    size_t elems = 1u;
    for (int32_t d : desc.dims) {
        if (d <= 0) {
            return 0u;
        }
        const size_t ud = static_cast<size_t>(d);
        if (elems > std::numeric_limits<size_t>::max() / ud) {
            return 0u;
        }
        elems *= ud;
    }
    if (elems > std::numeric_limits<size_t>::max() / elemBytes) {
        return 0u;
    }
    return elems * elemBytes;
}

bool IsKvOrDraftCacheName(const std::string& name) noexcept
{
    const std::string_view sv(name);
    return sv.rfind("kv_cache_", 0) == 0 || sv.rfind("draft_key", 0) == 0 || sv.rfind("draft_value", 0) == 0;
}

enum class BlobPolicy {
    Auto,
    Force,
    Disabled,
};

BlobPolicy ResolveBlobPolicy() noexcept
{
    const char* env = std::getenv("CANN_LM_BLOB_KV");
    if (env == nullptr || env[0] == '\0') {
        return BlobPolicy::Auto;
    }
    const std::string_view sv(env);
    if (sv == "0" || sv == "off" || sv == "false" || sv == "OFF" || sv == "FALSE") {
        return BlobPolicy::Disabled;
    }
    if (sv == "1" || sv == "on" || sv == "true" || sv == "ON" || sv == "TRUE") {
        return BlobPolicy::Force;
    }
    return BlobPolicy::Auto;
}

#if defined(__OHOS__)
struct OhosNativeBufferApi {
    using FnAlloc = OH_NativeBuffer* (*)(const OH_NativeBuffer_Config*);
    using FnUnref = int32_t (*)(OH_NativeBuffer*);
    using FnCreateWinBuf = OHNativeWindowBuffer* (*)(OH_NativeBuffer*);
    using FnDestroyWinBuf = void (*)(OHNativeWindowBuffer*);
    using FnGetHandle = BufferHandle* (*)(OHNativeWindowBuffer*);

    void* libNativeBuf = nullptr;
    void* libNativeWin = nullptr;
    FnAlloc alloc = nullptr;
    FnUnref unref = nullptr;
    FnCreateWinBuf createWinBuf = nullptr;
    FnDestroyWinBuf destroyWinBuf = nullptr;
    FnGetHandle getHandle = nullptr;

    OhosNativeBufferApi()
    {
        libNativeBuf = ::dlopen("libnative_buffer.so", RTLD_NOW | RTLD_LOCAL);
        libNativeWin = ::dlopen("libnative_window.so", RTLD_NOW | RTLD_LOCAL);
        void* hb = libNativeBuf ? libNativeBuf : RTLD_DEFAULT;
        void* hw = libNativeWin ? libNativeWin : RTLD_DEFAULT;
        alloc = reinterpret_cast<FnAlloc>(::dlsym(hb, "OH_NativeBuffer_Alloc"));
        unref = reinterpret_cast<FnUnref>(::dlsym(hb, "OH_NativeBuffer_Unreference"));
        createWinBuf = reinterpret_cast<FnCreateWinBuf>(
            ::dlsym(hw, "OH_NativeWindow_CreateNativeWindowBufferFromNativeBuffer"));
        destroyWinBuf = reinterpret_cast<FnDestroyWinBuf>(::dlsym(hw, "OH_NativeWindow_DestroyNativeWindowBuffer"));
        getHandle = reinterpret_cast<FnGetHandle>(::dlsym(hw, "OH_NativeWindow_GetBufferHandleFromNative"));
    }

    static const OhosNativeBufferApi& Get()
    {
        static const OhosNativeBufferApi instance;
        return instance;
    }

    bool Ready() const noexcept
    {
        return alloc != nullptr && unref != nullptr && createWinBuf != nullptr && destroyWinBuf != nullptr &&
               getHandle != nullptr;
    }
};

struct OhosGraphicBlobOwner {
    const OhosNativeBufferApi* api = nullptr;
    OH_NativeBuffer* nativeBuf = nullptr;
    OHNativeWindowBuffer* windowBuf = nullptr;
    ~OhosGraphicBlobOwner()
    {
        if (windowBuf != nullptr && api != nullptr && api->destroyWinBuf != nullptr) {
            api->destroyWinBuf(windowBuf);
            windowBuf = nullptr;
        }
        if (nativeBuf != nullptr && api != nullptr && api->unref != nullptr) {
            static_cast<void>(api->unref(nativeBuf));
            nativeBuf = nullptr;
        }
    }
};

bool AllocateOhosBlobDmaBuf(size_t bytes, BlobDmaBufHandle* out)
{
    if (!out || bytes == 0u || bytes > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    const auto& api = OhosNativeBufferApi::Get();
    if (!api.Ready()) {
        return false;
    }
    auto owner = std::make_shared<OhosGraphicBlobOwner>();
    owner->api = &api;

    OH_NativeBuffer_Config cfg{};
    cfg.width = static_cast<int32_t>(bytes);
    cfg.height = 1;
    cfg.format = NATIVEBUFFER_PIXEL_FMT_BLOB;
    cfg.usage = static_cast<int32_t>(NATIVEBUFFER_USAGE_CPU_READ | NATIVEBUFFER_USAGE_CPU_WRITE |
                                     NATIVEBUFFER_USAGE_MEM_DMA);
    owner->nativeBuf = api.alloc(&cfg);
    if (owner->nativeBuf == nullptr) {
        return false;
    }
    owner->windowBuf = api.createWinBuf(owner->nativeBuf);
    if (owner->windowBuf == nullptr) {
        return false;
    }
    const BufferHandle* bh = api.getHandle(owner->windowBuf);
    if (bh == nullptr || bh->fd < 0 || bh->size <= 0 || static_cast<size_t>(bh->size) < bytes) {
        return false;
    }
    out->fd = bh->fd;
    out->bytes = bytes;
    out->owner = std::move(owner);
    return true;
}
#endif

bool TryAllocateBlobDmaBuf(size_t bytes, BlobDmaBufHandle* out)
{
    if (!out || bytes == 0u || bytes > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    BlobDmaBufAllocFn hook;
    {
        std::lock_guard<std::mutex> lk(gBlobHookMtx);
        hook = gBlobHookFn;
    }
    if (hook) {
        return hook(bytes, out) && out->fd >= 0 && out->bytes >= bytes && out->owner != nullptr;
    }
#if defined(__OHOS__)
    return AllocateOhosBlobDmaBuf(bytes, out);
#else
    return false;
#endif
}

bool HasValid4dChannelFormat(const NDTensorDesc& desc) noexcept
{
    if (desc.dims.size() != 4u) {
        return false;
    }
    for (int32_t d : desc.dims) {
        if (d <= 0) {
            return false;
        }
    }
    return desc.format == Format::NCHW || desc.format == Format::NHWC;
}

struct FdTensorSlice {
    int fd = -1;
    size_t size = 0u;
    size_t offset = 0u;
};

bool HasPositive4dDims(const NDTensorDesc& desc)
{
    return desc.dims.size() == 4u && desc.dims[0] > 0 && desc.dims[1] > 0 && desc.dims[2] > 0 && desc.dims[3] > 0;
}

NN_Tensor* TryCreateNchw4dTensor(const NDTensorDesc& tensorDesc, const FdTensorSlice& slice)
{
    if (!HasPositive4dDims(tensorDesc) || tensorDesc.format == Format::NCHW) {
        return nullptr;
    }
    NDTensorDesc nchwDesc = tensorDesc;
    nchwDesc.format = Format::NCHW;
    auto nnDesc = Convert2NNTensorDesc(nchwDesc);
    return nnDesc != nullptr ? HIAI_NDK_NNTensor_CreateWithFd(nnDesc.get(), slice.fd, slice.size, slice.offset) :
                               nullptr;
}

NN_Tensor* TryCreateFlatNchwTensor(const std::string& tensorName, DataType dt, const FdTensorSlice& slice)
{
    const size_t elemBytes = ElementByteSize(dt);
    if (elemBytes == 0u || (slice.size % elemBytes) != 0u) {
        return nullptr;
    }
    const size_t elems = slice.size / elemBytes;
    if (elems == 0u || elems > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return nullptr;
    }
    NDTensorDesc flatDesc;
    flatDesc.dims = {static_cast<int32_t>(elems), 1, 1, 1};
    flatDesc.dataType = dt;
    flatDesc.format = Format::NCHW;
    flatDesc.tensorName = tensorName;
    auto nnDesc = Convert2NNTensorDesc(flatDesc);
    return nnDesc != nullptr ? HIAI_NDK_NNTensor_CreateWithFd(nnDesc.get(), slice.fd, slice.size, slice.offset) :
                               nullptr;
}

// Kirin X90 HiAI ROM's HIAI_MR_NDTensorBuffer_CreateFromNativeHandle_V3 rejects Format::ND
// ("unsupport tensorFormat: 2") and requires 4D NCHW/NHWC with channel > 0. Convert only the
// transient NN_TensorDesc passed to CreateWithFd while keeping NDTensorBufferNDKImpl::tensorDesc_
// unchanged for upper engine layers.
NN_Tensor* CreateNNTensorWithFdCompat(const NDTensorDesc& tensorDesc, NN_TensorDesc* origNnDesc, int fd, size_t size,
                                      size_t offset)
{
    if (fd < 0 || size == 0u) {
        return nullptr;
    }
    const FdTensorSlice slice{fd, size, offset};
    if (origNnDesc != nullptr && HasValid4dChannelFormat(tensorDesc)) {
        if (NN_Tensor* t = HIAI_NDK_NNTensor_CreateWithFd(origNnDesc, fd, size, offset); t != nullptr) {
            return t;
        }
    }
    // 1. Preserve 4D shape & dtype, switching format to NCHW (valid when dims[1] > 0).
    if (NN_Tensor* t = TryCreateNchw4dTensor(tensorDesc, slice); t != nullptr) {
        return t;
    }
    // 2. Reshape non-4D tensors to 4D NCHW [elems, 1, 1, 1] preserving dtype, then INT8 byte-flat fallback.
    if (NN_Tensor* t = TryCreateFlatNchwTensor(tensorDesc.tensorName, tensorDesc.dataType, slice); t != nullptr) {
        return t;
    }
    return (tensorDesc.dataType != DataType::INT8) ?
               TryCreateFlatNchwTensor(tensorDesc.tensorName, DataType::INT8, slice) :
               nullptr;
}

std::shared_ptr<INDTensorBuffer> TryCreateBlobBackedTensor(const NDTensorDesc& tensorDesc, NN_TensorDesc* nnTensorDesc,
                                                           size_t tensorBytes, bool fromIonFallback)
{
    BlobDmaBufHandle blob;
    if (!TryAllocateBlobDmaBuf(tensorBytes, &blob)) {
        return nullptr;
    }
    NN_Tensor* nnTensor = CreateNNTensorWithFdCompat(tensorDesc, nnTensorDesc, blob.fd, tensorBytes, 0);
    if (nnTensor == nullptr) {
        return nullptr;
    }
    if (HIAI_NDK_NNTensor_GetDataBuffer(nnTensor) == nullptr) {
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }
    auto wrapped = make_shared_nothrow<NDTensorBufferNDKImpl>(nnTensor, tensorDesc, std::move(blob.owner));
    if (wrapped == nullptr) {
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }
    static std::atomic<bool> loggedOnce{false};
    if (fromIonFallback || !loggedOnce.exchange(true, std::memory_order_relaxed)) {
        CANN_LLM_LOGI("tensor.blob_dmabuf: backed '%s' (%zu bytes) via Graphics BLOB DMA-BUF (fallback=%d)",
                      tensorDesc.tensorName.c_str(), tensorBytes, fromIonFallback ? 1 : 0);
    }
    return wrapped;
}

} // namespace

void SetBlobDmaBufAllocatorForTest(BlobDmaBufAllocFn fn)
{
    std::lock_guard<std::mutex> lk(gBlobHookMtx);
    gBlobHookFn = std::move(fn);
}

bool IsBlobDmaBufBacked(const std::shared_ptr<INDTensorBuffer>& tensor)
{
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    return impl != nullptr && impl->IsBlobBacked();
}

std::shared_ptr<INDTensorBuffer> CreateAliasedNDTensorBuffer(const NDTensorDesc& viewDesc,
                                                             const std::shared_ptr<INDTensorBuffer>& backing,
                                                             size_t offset)
{
    auto backingImpl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(backing);
    if (backingImpl == nullptr) {
        return nullptr;
    }
    const size_t viewBytes = ComputeTensorByteSize(viewDesc);
    const size_t backingBytes = backingImpl->GetSize();
    if (viewBytes == 0u || offset > backingBytes || viewBytes > backingBytes - offset) {
        return nullptr;
    }
    const int backingFd = backingImpl->GetResidentFd();
    if (backingFd < 0) {
        return nullptr;
    }
    auto nnTensorDesc = Convert2NNTensorDesc(viewDesc);
    if (nnTensorDesc == nullptr) {
        return nullptr;
    }
    NN_Tensor* nnTensor = CreateNNTensorWithFdCompat(viewDesc, nnTensorDesc.get(), backingFd, viewBytes, offset);
    if (nnTensor == nullptr) {
        return nullptr;
    }
    size_t actualSize = 0u;
    if (HIAI_NDK_NNTensor_GetSize(nnTensor, &actualSize) != SUCCESS || actualSize != viewBytes ||
        HIAI_NDK_NNTensor_GetDataBuffer(nnTensor) == nullptr) {
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }
    auto wrapped = make_shared_nothrow<NDTensorBufferNDKImpl>(
        nnTensor, viewDesc, std::static_pointer_cast<void>(backing), backingImpl->IsBlobBacked(),
        backingImpl->BackingIdentity());
    if (wrapped == nullptr) {
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }
    return wrapped;
}

bool TensorsShareBacking(const std::shared_ptr<INDTensorBuffer>& a, const std::shared_ptr<INDTensorBuffer>& b)
{
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (a.get() == b.get()) {
        return true;
    }
    auto implA = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(a);
    auto implB = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(b);
    if (implA != nullptr && implB != nullptr) {
        if (implA->BackingIdentity() == implB->BackingIdentity()) {
            return true;
        }
        const int fdA = implA->GetResidentFd();
        const int fdB = implB->GetResidentFd();
        if (fdA >= 0 && fdA == fdB) {
            return true;
        }
        void* dataA = implA->PeekData();
        void* dataB = implB->PeekData();
        return dataA != nullptr && dataA == dataB;
    }
    void* dataA = a->GetData();
    void* dataB = b->GetData();
    return dataA != nullptr && dataA == dataB;
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBufferFromNDK(const NDTensorDesc& tensorDesc)
{
    auto nnTensorDesc = Convert2NNTensorDesc(tensorDesc);
    if ((nnTensorDesc) == nullptr) {
        CANN_LLM_LOGE("nnTensorDescnull, return FAIL.");
        return nullptr;
    }

    const size_t tensorBytes = ComputeTensorByteSize(tensorDesc);
    const BlobPolicy policy = ResolveBlobPolicy();
    const bool aboveThreshold = tensorBytes >= kDefaultBlobThresholdBytes;
    const bool eligibleProactive = (policy == BlobPolicy::Force &&
                                    (aboveThreshold || IsKvOrDraftCacheName(tensorDesc.tensorName))) ||
                                   (policy == BlobPolicy::Auto && aboveThreshold);

    if (eligibleProactive) {
        if (auto blobTensor = TryCreateBlobBackedTensor(tensorDesc, nnTensorDesc.get(), tensorBytes, false);
            blobTensor != nullptr) {
            return blobTensor;
        }
    }

    NN_Tensor* nnTensor = HIAI_NDK_NNTensor_Create(nnTensorDesc.get());
    if ((nnTensor) == nullptr) {
        if (policy != BlobPolicy::Disabled && tensorBytes > 0u) {
            if (auto blobTensor = TryCreateBlobBackedTensor(tensorDesc, nnTensorDesc.get(), tensorBytes, true);
                blobTensor != nullptr) {
                return blobTensor;
            }
        }
        CANN_LLM_LOGE("nnTensornull, return FAIL.");
        return nullptr;
    }

    return make_shared_nothrow<NDTensorBufferNDKImpl>(nnTensor, tensorDesc);
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBufferFromNDK(const NDTensorDesc& tensorDesc, const void* data,
                                                             size_t dataSize)
{
    auto nnTensorDesc = Convert2NNTensorDesc(tensorDesc);
    if ((nnTensorDesc) == nullptr) {
        CANN_LLM_LOGE("nnTensorDescnull, return FAIL.");
        return nullptr;
    }

    NN_Tensor* nnTensor = HIAI_NDK_NNTensor_Create(nnTensorDesc.get());
    if ((nnTensor) == nullptr) {
        CANN_LLM_LOGE("nnTensornull, return FAIL.");
        return nullptr;
    }

    size_t tensorSize = 0;
    Status status = HIAI_NDK_NNTensor_GetSize(nnTensor, &tensorSize);
    if (status != SUCCESS || tensorSize != dataSize) {
        CANN_LLM_LOGE("mismatch buffer size.");
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }
    void* tensorData = HIAI_NDK_NNTensor_GetDataBuffer(nnTensor);
    if (memcpy_s(tensorData, tensorSize, data, tensorSize) != 0) {
        CANN_LLM_LOGE("memcpy buffer failed.");
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }

    return make_shared_nothrow<NDTensorBufferNDKImpl>(nnTensor, tensorDesc);
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBufferFromNDK(const NDTensorDesc& tensorDesc, const NativeHandle& handle)
{
    auto nnTensorDesc = Convert2NNTensorDesc(tensorDesc);
    if ((nnTensorDesc) == nullptr) {
        CANN_LLM_LOGE("nnTensorDescnull, return FAIL.");
        return nullptr;
    }

    if (!(handle.size > 0 && handle.offset >= 0)) {
        CANN_LLM_LOGE("%s is false, return %s.", "handle.size > 0 && handle.offset >= 0", "nullptr");
        return nullptr;
    }
    size_t size = handle.size;
    size_t offset = handle.offset;
    NN_Tensor* nnTensor = CreateNNTensorWithFdCompat(tensorDesc, nnTensorDesc.get(), handle.fd, size, offset);
    if ((nnTensor) == nullptr) {
        CANN_LLM_LOGE("nnTensornull, return FAIL.");
        return nullptr;
    }

    return make_shared_nothrow<NDTensorBufferNDKImpl>(nnTensor, tensorDesc);
}
} // namespace hiai
