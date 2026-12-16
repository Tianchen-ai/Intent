#include "intentdsl/levels/execution/block/decisions/Cuda.h"
#include <dlfcn.h>
namespace intentdsl::block {
namespace {
std::string probeCudaCalibration() {
  static const std::string detected = []() -> std::string {
    void *lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib)
      return "";
    using InitFn = int (*)(unsigned);
    using GetDevFn = int (*)(int *, int);
    using GetAttrFn = int (*)(int *, int, int);
    auto cuInit = reinterpret_cast<InitFn>(dlsym(lib, "cuInit"));
    auto cuDeviceGet = reinterpret_cast<GetDevFn>(dlsym(lib, "cuDeviceGet"));
    auto cuDeviceGetAttribute =
        reinterpret_cast<GetAttrFn>(dlsym(lib, "cuDeviceGetAttribute"));
    int dev = 0, major = 0, minor = 0;
    bool available = cuInit && cuDeviceGet && cuDeviceGetAttribute &&
                     cuInit(0) == 0 && cuDeviceGet(&dev, 0) == 0 &&
                     cuDeviceGetAttribute(&major, 75, dev) == 0 &&
                     cuDeviceGetAttribute(&minor, 76, dev) == 0;
    dlclose(lib);
    if (available) {
      int sm = major * 10 + minor;
      if (sm == 90)
        return "sm90";
      if (sm == 120)
        return "sm120";
    }
    return "";
  }();
  return detected;
}
} // namespace
llvm::Error bindCudaProfile(compilerinfra::TargetProfile &profile,
                            const llvm::json::Object &options) {
  profile.features.insert("native-binary64-math");
  if (options.getInteger("sm"))
    return llvm::Error::success();
  if (auto err = bindMathOptions(profile, options))
    return err;
  auto explicitName = options.getString("calibration");
  profile.services.calibrationProfile =
      explicitName ? explicitName->str() : probeCudaCalibration();
  return llvm::Error::success();
}
std::shared_ptr<MatrixTarget>
cudaMatrixTarget(llvm::StringRef unit, const llvm::json::Object &options,
                 MatrixTarget::ScaledAccess access, bool nativeMX,
                 bool mixedMX) {
  auto m = std::make_shared<MatrixTarget>();
  auto native = (unit + "::native-dot").str();
  m->estimate = (unit + "::matrix-issues").str();
  m->scaledAccess = access;
  m->nativeScaledDot = nativeMX;
  m->mixedScaledDot = mixedMX;
  m->structured.scaledE5M2 = true;
  m->structured.sparsePanels = true;
  m->structured.segmentedSlices = true;
  m->structured.routedSlices = true;
  m->structured.q4kRecordPanels = true;
  m->supportsSplitGroupedRhs = true;
  m->l2CacheBytes = options.getInteger("l2_cache_bytes").value_or(0);
  m->libraryGemmImpl = (unit + "::cublas-gemm").str();
  m->implementations = {{"contract", {native}},
                        {"window_contract", {native}},
                        {"q4k_dot", {(unit + "::row-collective").str()}}};
  auto &scaled = m->implementations["scaled_contract"];
  if (nativeMX)
    scaled.push_back((unit + "::scaled-mma").str());
  scaled.push_back(native);
  scaled.push_back((unit + "::row-collective").str());
  return m;
}
void legalizeBlockMath(mlir::OpPassManager &pm, kir::MathTarget target,
                       const compilerinfra::TargetProfile &profile) {
  kir::legalizeElementwise(pm, target,
                           profile.features.count("native-binary64-math"));
}
} // namespace intentdsl::block
