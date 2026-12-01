module {
  func.func @alibi_attention(%arg0: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg1: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg2: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg3: memref<?xf32, strided<[?], offset: ?>>, %arg4: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg5: f32) attributes {kir.abi = "[{\22name\22:\22q\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HQ\22,\22Q\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22k\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HK\22,\22K\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22v\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HK\22,\22K\22,\22DV\22],\22direction\22:\22In\22},{\22name\22:\22slopes\22,\22dtype\22:\22f32\22,\22dims\22:[\22HQ\22],\22direction\22:\22In\22},{\22name\22:\22y\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HQ\22,\22Q\22,\22DV\22],\22direction\22:\22Out\22},{\22name\22:\22scale\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]", kir.normalization = "online-eligible"} {
    "kir.owner_space"(%arg0, %arg0, %arg0) <{axes = array<i64: 0, 1, 2>}> ({
    ^bb0(%arg6: index, %arg7: index, %arg8: index):
      %c4 = arith.constant 4 : index
      %0 = arith.floordivsi %arg7, %c4 : index
      %1 = memref.load %arg3[%arg7] : memref<?xf32, strided<[?], offset: ?>>
      %2 = arith.index_cast %arg8 : index to i64
      %3 = arith.sitofp %2 : i64 to f32
      %4 = "kir.slice_read"(%arg0, %arg6, %arg7, %arg8) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
      %5 = arith.extf %4 : tensor<?xbf16> to tensor<?xf32>
      %cst = arith.constant 1.44269502 : f32
      %cst_0 = arith.constant 0xFF800000 : f32
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %dim = memref.dim %arg1, %c2 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %c1 = arith.constant 1 : index
      %6 = scf.for %arg9 = %c0 to %dim step %c1 iter_args(%arg10 = %cst_0) -> (f32) {
        %14 = "kir.slice_read"(%arg1, %arg6, %0, %arg9) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %15 = arith.extf %14 : tensor<?xbf16> to tensor<?xf32>
        %16 = arith.index_cast %arg9 : index to i64
        %17 = arith.sitofp %16 : i64 to f32
        %18 = arith.subf %17, %3 : f32
        %19 = arith.mulf %1, %18 : f32
        %20 = arith.mulf %5, %15 : tensor<?xf32>
        %21 = "kir.lane_sum"(%20) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %22 = arith.mulf %21, %arg5 : f32
        %23 = arith.addf %22, %19 {kir.contract_operands = array<i64: 0>} : f32
        %24 = arith.mulf %23, %cst : f32
        %25 = arith.cmpi sge, %arg8, %arg9 : index
        %26 = scf.if %25 -> (f32) {
          scf.yield %24 : f32
        } else {
          %cst_10 = arith.constant 0xFF800000 : f32
          scf.yield %cst_10 : f32
        }
        %27 = arith.maxnumf %arg10, %26 fastmath<reassoc> : f32
        scf.yield %27 : f32
      } {kir.reassociate}
      %cst_1 = arith.constant 0.000000e+00 : f32
      %cst_2 = arith.constant 0.000000e+00 : f32
      %7 = "kir.lane_splat"(%cst_2, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %c0_3 = arith.constant 0 : index
      %c2_4 = arith.constant 2 : index
      %dim_5 = memref.dim %arg1, %c2_4 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %c1_6 = arith.constant 1 : index
      %8:2 = scf.for %arg9 = %c0_3 to %dim_5 step %c1_6 iter_args(%arg10 = %cst_1, %arg11 = %7) -> (f32, tensor<?xf32>) {
        %14 = "kir.slice_read"(%arg1, %arg6, %0, %arg9) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %15 = arith.extf %14 : tensor<?xbf16> to tensor<?xf32>
        %16 = arith.index_cast %arg9 : index to i64
        %17 = arith.sitofp %16 : i64 to f32
        %18 = arith.subf %17, %3 : f32
        %19 = arith.mulf %1, %18 : f32
        %20 = arith.mulf %5, %15 : tensor<?xf32>
        %21 = "kir.lane_sum"(%20) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %22 = arith.mulf %21, %arg5 : f32
        %23 = arith.addf %22, %19 {kir.contract_operands = array<i64: 0>} : f32
        %24 = arith.mulf %23, %cst : f32
        %25 = arith.cmpi sge, %arg8, %arg9 : index
        %26 = scf.if %25 -> (f32) {
          %35 = arith.subf %24, %6 : f32
          %36 = math.exp2 %35 fastmath<afn> {"denormal-fp-math" = "preserve-sign"} : f32
          scf.yield %36 : f32
        } else {
          %cst_10 = arith.constant 0.000000e+00 : f32
          scf.yield %cst_10 : f32
        }
        %27 = arith.addf %arg10, %26 fastmath<reassoc> : f32
        %28 = arith.truncf %26 : f32 to bf16
        %29 = arith.extf %28 : bf16 to f32
        %30 = "kir.slice_read"(%arg2, %arg6, %0, %arg9) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %31 = arith.extf %30 : tensor<?xbf16> to tensor<?xf32>
        %32 = "kir.lane_splat"(%29, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
        %33 = arith.mulf %31, %32 : tensor<?xf32>
        %34 = arith.addf %arg11, %33 fastmath<reassoc> {kir.contract_operands = array<i64: 1>} : tensor<?xf32>
        scf.yield %27, %34 : f32, tensor<?xf32>
      } {kir.reassociate}
      %c2_7 = arith.constant 2 : index
      %dim_8 = memref.dim %arg1, %c2_7 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %c0_9 = arith.constant 0 : index
      %9 = arith.cmpi eq, %dim_8, %c0_9 : index
      %10 = scf.if %9 -> (f32) {
        %cst_10 = arith.constant 0.000000e+00 : f32
        scf.yield %cst_10 : f32
      } else {
        %cst_10 = arith.constant 1.000000e+00 : f32
        %14 = arith.divf %cst_10, %8#0 fastmath<arcp,afn> {"denormal-fp-math" = "preserve-sign"} : f32
        scf.yield %14 : f32
      }
      %11 = "kir.lane_splat"(%10, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %12 = arith.mulf %8#1, %11 : tensor<?xf32>
      %13 = arith.truncf %12 : tensor<?xf32> to tensor<?xbf16>
      "kir.slice_write"(%13, %arg4, %arg6, %arg7, %arg8) <{axis = 3 : i64}> : (tensor<?xbf16>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> ()
    return
  }
}
