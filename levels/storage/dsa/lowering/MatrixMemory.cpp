#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/ScaledPanels.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/PanelMap.h"
using namespace mlir;
namespace intentdsl::dsa {
LogicalResult matrixMemory(LocalMemory &b,block::MatrixAccess &p) {
  auto &setup=p.fold.getRegion(0).front().front();
  if(setup.hasAttr("library_impl"))return success();
  auto m=p.tile[0],n=p.tile[1],k=p.tile[2];
  auto elem=cast<MemRefType>(p.dot.getOperand(0).getType()).getElementType();
  Type f32=b.getF32Type(),half=b.getF16Type();auto i32=b.getI32Type(),i8=b.getI8Type();
  auto kind=p.dot.getName().stripDialect();
  bool quant=kind=="quant_contract",sparse=kind=="sparse_matrix",mx=kind=="scaled_contract",window=kind=="window_contract";
  bool intDot=!quant && !sparse && !mx && elem.isInteger(8);
  bool checked=elem.isBF16() && !kir::permitsBf16Dot(&p.dot);
  Type acc=intDot?Type(i32):Type(f32);
  auto core=setup.getAttrOfType<DenseI64ArrayAttr>("dsa.core_tile");
  auto priv=[&](StringRef role,Type t,int64_t elements,int64_t copies=1){b.privateBuffer(role,t,elements,copies);};
  auto shared=[&](StringRef role,Type t,int64_t elements,int64_t copies=1){b.add(role,"shared",t,elements,copies);};
  auto filter=[&](StringRef role,Type t,int64_t elements,int64_t copies=1){b.add(role,"weights",t,elements,copies);};
  int64_t banks=core?setup.getAttrOfType<IntegerAttr>("dsa.filter_banks").getInt():1;
  int64_t inputRows=core?setup.getAttrOfType<IntegerAttr>("dsa.input_stage_rows").getInt():m;
  int64_t columns=core?core[1]/banks:n;
  priv("accumulators",acc,(core?core[0]:m)*columns,banks);
  if(setup.getAttrOfType<StringAttr>("dsa.writeback")=="pitched-dma") {
    llvm::DenseMap<Value,int64_t> uses;
    for(auto &op:p.domain.getRegion(0).front())
      if(op.getName().stripDialect()=="add_columns")++uses[op.getOperand(1)];
    for(auto [bias,count]:uses)priv("bias_"+std::to_string(p.slot(bias)),cast<MemRefType>(bias.getType()).getElementType(),columns,count);
  }
  if(quant) {
    auto spec=kir::quantFormatSpec(p.dot);
    if(!spec || spec->roleLayout!=kir::QuantRoleLayout::BlockScaledPair)return p.dot.emitError("no DSA panel layout for this quantized format");
    auto g=setup.getAttrOfType<IntegerAttr>("dsa.groups_per_panel").getInt();
    auto pitch=g*spec->recordBytes, depth=std::max<int64_t>(64,g*spec->blockElements);
    auto total=p.shape[2]/spec->blockElements;
    b.extent("record_pitch",pitch); b.extent("convolution_depth",depth);
    b.extent("reduction_pitch",total*spec->recordBytes);
    priv("packed_left",i8,llvm::alignTo(inputRows*pitch,64));priv("packed_right",i8,llvm::alignTo(columns*pitch,64));
    priv("left_scales",i8,llvm::alignTo(inputRows*g,64));priv("right_scales",i8,llvm::alignTo(columns*g,64));
    filter(core?"filters":"decode_filter",half,columns*depth,banks);
    priv("decoded_row",f32,spec->blockElements*columns);priv("scale_tmp",f32,columns);
    priv("lut",i32,256);
    bool vector=spec->packBits==4 && spec->packFactor==2 && columns==64 && depth==g*spec->blockElements;
    if(core || vector){
      auto rows=core?inputRows:std::max(inputRows,columns);
      priv("decode_indices",i32,llvm::alignTo(rows*pitch,64));
      priv("decode_scales",half,std::max<int64_t>(8192,llvm::alignTo(rows*g*2,64)));
      priv("decode_transpose",half,rows*depth);
    }
    if(core) {
      shared("shared_left",half,m*depth);shared("shared_right",half,n*depth);shared("shared_flag",i32,32);
      priv("left",half,inputRows*depth,2);
      if(setup.getAttrOfType<IntegerAttr>("dsa.resident_groups").getInt()) {
        shared("resident_left",i8,m*total*spec->recordBytes);shared("resident_right",i8,n*total*spec->recordBytes);
        shared("resident_left_scales",i8,m*total);shared("resident_right_scales",i8,n*total);
      }
    } else{priv("left_half",half,m*depth);priv("decode_transposed",half,n*depth);}
    return success();
  }
  if(core) {
    shared("shared_left",elem,m*k,2);shared("shared_right",elem,n*k,2);
    auto &rhs=*setup.getRegion(0).front().front().getNextNode();
    if(rhs.getAttrOfType<StringAttr>("dsa.transfer")!="filter-major-dma")shared("shared_transpose",elem,n*k);
    filter("filters",elem,columns*k,banks);priv("left",elem,inputRows*k,2);
    if(intDot)priv("partial",f32,inputRows*columns);
    if(checked){priv("magnitude",elem,4096);priv("guard",elem,4096);priv("transpose_guard",elem,columns*k);}
    return success();
  }
  if(checked)priv("guard",elem,k*n);
  if(sparse) {
    priv("sparse_left",elem,m*k);priv("sparse_right",elem,n*k);filter("sparse_filter",elem,n*k);
  } else if(mx) {
    auto st=p.dot.getAttrOfType<TypeAttr>("kir.storage");
    auto fmt=st?dyn_cast<kir::MX8Type>(st.getValue()):kir::MX8Type{};
    if(!fmt)return p.dot.emitError("no native DSA buffer layout for MX8 format");
    priv("decoded_row",f32,fmt.getLayout().group*n);priv("scale_tmp",f32,n);
  } else {
    priv("left",elem,m*k);priv("right",elem,n*k);
    if(elem.isBF16() || elem.isF16() || intDot){priv("transposed",elem,k*n);filter("filters",elem,k*n);}
    if(intDot)priv("partial",f32,m*n);
  }
  if(window){
    priv("mapped",f32,k*n);priv("steps",f32,k);priv("prefix",f32,k);priv("scales",f32,k);priv("exp_scratch",f32,std::max<int64_t>(k,64));
    auto &rhs=*setup.getRegion(0).front().front().getNextNode();
    if(rhs.getAttrOfType<StringAttr>("dsa.transfer")=="mapped-filter-major-dma"){
      auto &map=p.dot.getRegion(0).front();auto stop=kir::rowScale(p.dot);
      DenseSet<Value> vectors{map.getArgument(1),map.getArgument(2)};
      if(!isa<BlockArgument>(stop)){
        int64_t intermediates=0;
        for(auto &op:map.without_terminator()){
          if(op.getResult(0)==stop)break;
          if(llvm::any_of(op.getOperands(),[&](Value v){return vectors.contains(v);})) {
            vectors.insert(op.getResult(0));++intermediates;
          }
        }
        if(intermediates)priv("scale_intermediate",f32,k,intermediates);
      }
    }
  }
  return success();
}
} // namespace intentdsl::dsa
