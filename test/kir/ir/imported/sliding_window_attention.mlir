module {
  func.func @sliding_window_attention(%arg0: memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, %arg1: memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, %arg2: memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, %arg3: memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, %arg4: f32, %arg5: i32) attributes {kir.abi = "[{\22name\22:\22q\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22HQ\22,\22Q\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22k\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22HK\22,\22K\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22v\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22HK\22,\22K\22,\22DV\22],\22direction\22:\22In\22},{\22name\22:\22y\22,\22dtype\22:\22f16\22,\22dims\22:[\22B\22,\22HQ\22,\22Q\22,\22DV\22],\22direction\22:\22Out\22},{\22name\22:\22scale\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22},{\22name\22:\22window\22,\22dtype\22:\22i32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]", kir.normalization = "online-eligible"} {
    "kir.owner_space"(%arg0, %arg0, %arg0) <{axes = array<i64: 0, 1, 2>}> ({
    ^bb0(%arg6: index, %arg7: index, %arg8: index):
      %c4 = arith.constant 4 : index
      %0 = arith.floordivsi %arg7, %c4 : index
      %1 = arith.index_cast %arg5 : i32 to index
      %c1 = arith.constant 1 : index
      %2 = arith.addi %arg8, %c1 : index
      %3 = arith.cmpi sge, %2, %1 : index
      %4 = scf.if %3 -> (index) {
        %c1_6 = arith.constant 1 : index
        %19 = arith.addi %arg8, %c1_6 : index
        %20 = arith.subi %19, %1 : index
        scf.yield %20 : index
      } else {
        %c0 = arith.constant 0 : index
        scf.yield %c0 : index
      }
      %c1_0 = arith.constant 1 : index
      %5 = arith.addi %arg8, %c1_0 : index
      %c2 = arith.constant 2 : index
      %dim = memref.dim %arg1, %c2 : memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>
      %6 = arith.cmpi slt, %5, %dim : index
      %7 = scf.if %6 -> (index) {
        %c1_6 = arith.constant 1 : index
        %19 = arith.addi %arg8, %c1_6 : index
        scf.yield %19 : index
      } else {
        %c2_6 = arith.constant 2 : index
        %dim_7 = memref.dim %arg1, %c2_6 : memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>
        scf.yield %dim_7 : index
      }
      %8 = "kir.slice_read"(%arg0, %arg6, %arg7, %arg8) <{axis = 3 : i64}> : (memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xf16>
      %9 = arith.extf %8 : tensor<?xf16> to tensor<?xf32>
      %cst = arith.constant 1.44269502 : f32
      %10 = arith.mulf %arg4, %cst : f32
      %cst_1 = arith.constant 0xFF800000 : f32
      %c1_2 = arith.constant 1 : index
      %11 = scf.for %arg9 = %4 to %7 step %c1_2 iter_args(%arg10 = %cst_1) -> (f32) {
        %19 = "kir.slice_read"(%arg1, %arg6, %0, %arg9) <{axis = 3 : i64}> : (memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xf16>
        %20 = arith.extf %19 : tensor<?xf16> to tensor<?xf32>
        %21 = arith.mulf %9, %20 : tensor<?xf32>
        %22 = "kir.lane_sum"(%21) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %23 = arith.mulf %22, %10 : f32
        %24 = arith.maxnumf %arg10, %23 fastmath<reassoc> : f32
        scf.yield %24 : f32
      } {kir.reassociate}
      %cst_3 = arith.constant 0.000000e+00 : f32
      %cst_4 = arith.constant 0.000000e+00 : f32
      %12 = "kir.lane_splat"(%cst_4, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %c1_5 = arith.constant 1 : index
      %13:2 = scf.for %arg9 = %4 to %7 step %c1_5 iter_args(%arg10 = %cst_3, %arg11 = %12) -> (f32, tensor<?xf32>) {
        %19 = "kir.slice_read"(%arg1, %arg6, %0, %arg9) <{axis = 3 : i64}> : (memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xf16>
        %20 = arith.extf %19 : tensor<?xf16> to tensor<?xf32>
        %21 = arith.mulf %9, %20 : tensor<?xf32>
        %22 = "kir.lane_sum"(%21) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %23 = arith.mulf %22, %10 : f32
        %24 = arith.subf %23, %11 : f32
        %25 = math.exp2 %24 fastmath<afn> {"denormal-fp-math" = "preserve-sign"} : f32
        %26 = arith.addf %arg10, %25 fastmath<reassoc> : f32
        %27 = arith.truncf %25 : f32 to f16
        %28 = arith.extf %27 : f16 to f32
        %29 = "kir.slice_read"(%arg2, %arg6, %0, %arg9) <{axis = 3 : i64}> : (memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xf16>
        %30 = arith.extf %29 : tensor<?xf16> to tensor<?xf32>
        %31 = "kir.lane_splat"(%28, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
        %32 = arith.mulf %30, %31 : tensor<?xf32>
        %33 = arith.addf %arg11, %32 fastmath<reassoc> {kir.contract_operands = array<i64: 1>} : tensor<?xf32>
        scf.yield %26, %33 : f32, tensor<?xf32>
      } {kir.reassociate}
      %14 = arith.cmpi slt, %4, %7 : index
      %15 = scf.if %14 -> (f32) {
        %cst_6 = arith.constant 1.000000e+00 : f32
        %19 = arith.divf %cst_6, %13#0 fastmath<arcp,afn> {"denormal-fp-math" = "preserve-sign"} : f32
        scf.yield %19 : f32
      } else {
        %cst_6 = arith.constant 0.000000e+00 : f32
        scf.yield %cst_6 : f32
      }
      %16 = "kir.lane_splat"(%15, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %17 = arith.mulf %13#1, %16 : tensor<?xf32>
      %18 = arith.truncf %17 : tensor<?xf32> to tensor<?xf16>
      "kir.slice_write"(%18, %arg3, %arg6, %arg7, %arg8) <{axis = 3 : i64}> : (tensor<?xf16>, memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>>) -> ()
    return
  }
}
