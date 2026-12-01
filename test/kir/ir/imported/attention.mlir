module {
  func.func @attention(%arg0: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg1: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg2: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg3: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg4: f32) attributes {kir.abi = "[{\22name\22:\22q\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HQ\22,\22Q\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22k\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HK\22,\22K\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22v\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HK\22,\22K\22,\22DV\22],\22direction\22:\22In\22},{\22name\22:\22y\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HQ\22,\22Q\22,\22DV\22],\22direction\22:\22Out\22},{\22name\22:\22scale\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]", kir.normalization = "online-eligible"} {
    "kir.owner_space"(%arg0, %arg0, %arg0) <{axes = array<i64: 0, 1, 2>}> ({
    ^bb0(%arg5: index, %arg6: index, %arg7: index):
      %c4 = arith.constant 4 : index
      %0 = arith.floordivsi %arg6, %c4 : index
      %1 = "kir.slice_read"(%arg0, %arg5, %arg6, %arg7) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
      %2 = arith.extf %1 : tensor<?xbf16> to tensor<?xf32>
      %cst = arith.constant 1.44269502 : f32
      %3 = arith.mulf %arg4, %cst : f32
      %cst_0 = arith.constant 0xFF800000 : f32
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %dim = memref.dim %arg1, %c2 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %c1 = arith.constant 1 : index
      %4 = scf.for %arg8 = %c0 to %dim step %c1 iter_args(%arg9 = %cst_0) -> (f32) {
        %12 = "kir.slice_read"(%arg1, %arg5, %0, %arg8) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %13 = arith.extf %12 : tensor<?xbf16> to tensor<?xf32>
        %14 = arith.mulf %2, %13 : tensor<?xf32>
        %15 = "kir.lane_sum"(%14) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %16 = arith.mulf %15, %3 : f32
        %17 = arith.cmpi sge, %arg7, %arg8 : index
        %18 = scf.if %17 -> (f32) {
          scf.yield %16 : f32
        } else {
          %cst_10 = arith.constant 0xFF800000 : f32
          scf.yield %cst_10 : f32
        }
        %19 = arith.maxnumf %arg9, %18 fastmath<reassoc> : f32
        scf.yield %19 : f32
      } {kir.reassociate}
      %cst_1 = arith.constant 0.000000e+00 : f32
      %cst_2 = arith.constant 0.000000e+00 : f32
      %5 = "kir.lane_splat"(%cst_2, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %c0_3 = arith.constant 0 : index
      %c2_4 = arith.constant 2 : index
      %dim_5 = memref.dim %arg1, %c2_4 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %c1_6 = arith.constant 1 : index
      %6:2 = scf.for %arg8 = %c0_3 to %dim_5 step %c1_6 iter_args(%arg9 = %cst_1, %arg10 = %5) -> (f32, tensor<?xf32>) {
        %12 = "kir.slice_read"(%arg1, %arg5, %0, %arg8) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %13 = arith.extf %12 : tensor<?xbf16> to tensor<?xf32>
        %14 = arith.mulf %2, %13 : tensor<?xf32>
        %15 = "kir.lane_sum"(%14) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %16 = arith.mulf %15, %3 : f32
        %17 = arith.cmpi sge, %arg7, %arg8 : index
        %18 = scf.if %17 -> (f32) {
          %27 = arith.subf %16, %4 : f32
          %28 = math.exp2 %27 fastmath<afn> {"denormal-fp-math" = "preserve-sign"} : f32
          scf.yield %28 : f32
        } else {
          %cst_10 = arith.constant 0.000000e+00 : f32
          scf.yield %cst_10 : f32
        }
        %19 = arith.addf %arg9, %18 fastmath<reassoc> : f32
        %20 = arith.truncf %18 : f32 to bf16
        %21 = arith.extf %20 : bf16 to f32
        %22 = "kir.slice_read"(%arg2, %arg5, %0, %arg8) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %23 = arith.extf %22 : tensor<?xbf16> to tensor<?xf32>
        %24 = "kir.lane_splat"(%21, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
        %25 = arith.mulf %23, %24 : tensor<?xf32>
        %26 = arith.addf %arg10, %25 fastmath<reassoc> {kir.contract_operands = array<i64: 1>} : tensor<?xf32>
        scf.yield %19, %26 : f32, tensor<?xf32>
      } {kir.reassociate}
      %c2_7 = arith.constant 2 : index
      %dim_8 = memref.dim %arg1, %c2_7 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %c0_9 = arith.constant 0 : index
      %7 = arith.cmpi eq, %dim_8, %c0_9 : index
      %8 = scf.if %7 -> (f32) {
        %cst_10 = arith.constant 0.000000e+00 : f32
        scf.yield %cst_10 : f32
      } else {
        %cst_10 = arith.constant 1.000000e+00 : f32
        %12 = arith.divf %cst_10, %6#0 fastmath<arcp,afn> {"denormal-fp-math" = "preserve-sign"} : f32
        scf.yield %12 : f32
      }
      %9 = "kir.lane_splat"(%8, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %10 = arith.mulf %6#1, %9 : tensor<?xf32>
      %11 = arith.truncf %10 : tensor<?xf32> to tensor<?xbf16>
      "kir.slice_write"(%11, %arg3, %arg5, %arg6, %arg7) <{axis = 3 : i64}> : (tensor<?xbf16>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> ()
    return
  }
}
