module {
  func.func @grouped_partials(%arg0: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg1: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg2: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg3: memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, %arg4: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg5: f32) attributes {kir.abi = "[{\22name\22:\22q\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22H\22,1,\22D\22],\22direction\22:\22In\22},{\22name\22:\22keys\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22KV\22,\22T\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22values\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22KV\22,\22T\22,\22V\22],\22direction\22:\22In\22},{\22name\22:\22logs\22,\22dtype\22:\22f32\22,\22dims\22:[\22B\22,\22H\22,\22S\22],\22direction\22:\22Out\22},{\22name\22:\22partial\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22H\22,\22S\22,\22V\22],\22direction\22:\22Out\22},{\22name\22:\22scale\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]", kir.normalization = "online-eligible"} {
    "kir.owner_space"(%arg0, %arg0, %arg3) <{axes = array<i64: 0, 1, 2>}> ({
    ^bb0(%arg6: index, %arg7: index, %arg8: index):
      %c4 = arith.constant 4 : index
      %0 = arith.floordivsi %arg7, %c4 : index
      %c256 = arith.constant 256 : index
      %1 = arith.muli %arg8, %c256 : index
      %c256_0 = arith.constant 256 : index
      %2 = arith.addi %1, %c256_0 : index
      %c2 = arith.constant 2 : index
      %dim = memref.dim %arg1, %c2 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %3 = arith.cmpi slt, %2, %dim : index
      %4 = scf.if %3 -> (index) {
        %c256_5 = arith.constant 256 : index
        %18 = arith.addi %1, %c256_5 : index
        scf.yield %18 : index
      } else {
        %c2_5 = arith.constant 2 : index
        %dim_6 = memref.dim %arg1, %c2_5 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
        scf.yield %dim_6 : index
      }
      %c0 = arith.constant 0 : index
      %5 = "kir.slice_read"(%arg0, %arg6, %arg7, %c0) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
      %6 = arith.extf %5 : tensor<?xbf16> to tensor<?xf32>
      %cst = arith.constant 1.44269502 : f32
      %7 = arith.mulf %arg5, %cst : f32
      %cst_1 = arith.constant 0xFF800000 : f32
      %c1 = arith.constant 1 : index
      %8 = scf.for %arg9 = %1 to %4 step %c1 iter_args(%arg10 = %cst_1) -> (f32) {
        %18 = "kir.slice_read"(%arg1, %arg6, %0, %arg9) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %19 = arith.extf %18 : tensor<?xbf16> to tensor<?xf32>
        %20 = arith.mulf %6, %19 : tensor<?xf32>
        %21 = "kir.lane_sum"(%20) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %22 = arith.mulf %21, %7 : f32
        %23 = arith.maxnumf %arg10, %22 fastmath<reassoc> : f32
        scf.yield %23 : f32
      } {kir.reassociate}
      %cst_2 = arith.constant 0.000000e+00 : f32
      %cst_3 = arith.constant 0.000000e+00 : f32
      %9 = "kir.lane_splat"(%cst_3, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %c1_4 = arith.constant 1 : index
      %10:2 = scf.for %arg9 = %1 to %4 step %c1_4 iter_args(%arg10 = %cst_2, %arg11 = %9) -> (f32, tensor<?xf32>) {
        %18 = "kir.slice_read"(%arg1, %arg6, %0, %arg9) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %19 = arith.extf %18 : tensor<?xbf16> to tensor<?xf32>
        %20 = arith.mulf %6, %19 : tensor<?xf32>
        %21 = "kir.lane_sum"(%20) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %22 = arith.mulf %21, %7 : f32
        %23 = arith.subf %22, %8 {kir.contract_operands = array<i64: 0>} : f32
        %24 = math.exp2 %23 fastmath<afn> {"denormal-fp-math" = "preserve-sign"} : f32
        %25 = arith.addf %arg10, %24 fastmath<reassoc> : f32
        %26 = "kir.slice_read"(%arg2, %arg6, %0, %arg9) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %27 = arith.extf %26 : tensor<?xbf16> to tensor<?xf32>
        %28 = arith.truncf %24 : f32 to bf16
        %29 = arith.extf %28 : bf16 to f32
        %30 = "kir.lane_splat"(%29, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
        %31 = arith.mulf %27, %30 : tensor<?xf32>
        %32 = arith.addf %arg11, %31 fastmath<reassoc> {kir.contract_operands = array<i64: 1>} : tensor<?xf32>
        scf.yield %25, %32 : f32, tensor<?xf32>
      } {kir.reassociate}
      %11 = arith.cmpi slt, %1, %4 : index
      %12 = scf.if %11 -> (f32) {
        %cst_5 = arith.constant 1.000000e+00 : f32
        %18 = arith.divf %cst_5, %10#0 fastmath<arcp,afn> {"denormal-fp-math" = "preserve-sign"} : f32
        scf.yield %18 : f32
      } else {
        %cst_5 = arith.constant 0.000000e+00 : f32
        scf.yield %cst_5 : f32
      }
      %13 = "kir.lane_splat"(%12, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %14 = arith.mulf %10#1, %13 : tensor<?xf32>
      %15 = arith.truncf %14 : tensor<?xf32> to tensor<?xbf16>
      "kir.slice_write"(%15, %arg4, %arg6, %arg7, %arg8) <{axis = 3 : i64}> : (tensor<?xbf16>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> ()
      %16 = arith.cmpi slt, %1, %4 : index
      %17 = scf.if %16 -> (f32) {
        %18 = math.log %10#0 : f32
        %cst_5 = arith.constant 1.44269502 : f32
        %19 = arith.mulf %18, %cst_5 : f32
        %20 = arith.addf %8, %19 {kir.contract_operands = array<i64: 1>} : f32
        scf.yield %20 : f32
      } else {
        %cst_5 = arith.constant 0xFF800000 : f32
        scf.yield %cst_5 : f32
      }
      memref.store %17, %arg3[%arg6, %arg7, %arg8] : memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>
      "kir.end"() : () -> ()
    }) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>) -> ()
    return
  }
}
