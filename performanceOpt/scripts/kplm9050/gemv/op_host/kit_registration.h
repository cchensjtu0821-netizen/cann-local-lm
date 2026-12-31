#pragma once
// The mobile CANN 9.3 header only registers CTilingDataClassFactory.
// The CANN Kit OMG plugin also looks up the tiling structure by class name.
namespace optiling {
class TilingDataClassFactory {
 public:
    static TilingDataClassFactory& GetInstance();
    void RecordTilingDataClassName(const char*,const char*);
};
struct KplmRegisterTilingName {
    KplmRegisterTilingName(){
        TilingDataClassFactory::GetInstance().RecordTilingDataClassName("KplmW4Gemv","KplmW4GemvTilingData");
    }
};
static KplmRegisterTilingName registerKplm;
}
