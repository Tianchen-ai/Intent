module {
  func.func @attention_unscaled_max(%arg0: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg1: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg2: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg3: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg4: f32) attributes {"denormal-fp-math" = "preserve-sign", kir.abi = "[{\22name\22:\22q\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HQ\22,\22Q\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22k\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HK\22,\22K\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22v\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HK\22,\22K\22,\22DV\22],\22direction\22:\22In\22},{\22name\22:\22y\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22HQ\22,\22Q\22,\22DV\22],\22direction\22:\22Out\22},{\22name\22:\22scale\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]", kir.normalization = "online-eligible"} {
    "kir.owner_space"(%arg0, %arg0, %arg0) <{axes = array<i64: 0, 1, 2>}> ({
    ^bb0(%arg5: index, %arg6: index, %arg7: index):
      %c4 = arith.constant 4 : index
      %0 = arith.floordivsi %arg6, %c4 : index
      %1 = "kir.slice_read"(%arg0, %arg5, %arg6, %arg7) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
      %2 = arith.extf %1 : tensor<?xbf16> to tensor<?xf32>
      %cst = arith.constant 0xFF800000 : f32
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %dim = memref.dim %arg1, %c2 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %c1 = arith.constant 1 : index
      %3 = scf.for %arg8 = %c0 to %dim step %c1 iter_args(%arg9 = %cst) -> (f32) {
        %11 = "kir.slice_read"(%arg1, %arg5, %0, %arg8) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %12 = arith.extf %11 : tensor<?xbf16> to tensor<?xf32>
        %13 = arith.mulf %2, %12 : tensor<?xf32>
        %14 = "kir.lane_sum"(%13) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %15 = arith.cmpi sge, %arg7, %arg8 : index
        %16 = scf.if %15 -> (f32) {
          scf.yield %14 : f32
        } else {
          %cst_9 = arith.constant 0xFF800000 : f32
          scf.yield %cst_9 : f32
        }
        %17 = arith.maxnumf %arg9, %16 fastmath<reassoc> : f32
        scf.yield %17 : f32
      } {kir.reassociate}
      %cst_0 = arith.constant 0.000000e+00 : f32
      %cst_1 = arith.constant 0.000000e+00 : f32
      %4 = "kir.lane_splat"(%cst_1, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %c0_2 = arith.constant 0 : index
      %c2_3 = arith.constant 2 : index
      %dim_4 = memref.dim %arg1, %c2_3 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %c1_5 = arith.constant 1 : index
      %5:2 = scf.for %arg8 = %c0_2 to %dim_4 step %c1_5 iter_args(%arg9 = %cst_0, %arg10 = %4) -> (f32, tensor<?xf32>) {
        %11 = "kir.slice_read"(%arg1, %arg5, %0, %arg8) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %12 = arith.extf %11 : tensor<?xbf16> to tensor<?xf32>
        %13 = arith.mulf %2, %12 : tensor<?xf32>
        %14 = "kir.lane_sum"(%13) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %15 = arith.cmpi sge, %arg7, %arg8 : index
        %16 = scf.if %15 -> (f32) {
          %25 = arith.subf %14, %3 : f32
          %26 = arith.mulf %25, %arg4 : f32
          %27 = math.exp %26 : f32
          scf.yield %27 : f32
        } else {
          %cst_9 = arith.constant 0.000000e+00 : f32
          scf.yield %cst_9 : f32
        }
        %17 = arith.addf %arg9, %16 fastmath<reassoc> : f32
        %18 = arith.truncf %16 : f32 to bf16
        %19 = arith.extf %18 : bf16 to f32
        %20 = "kir.slice_read"(%arg2, %arg5, %0, %arg8) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %21 = arith.extf %20 : tensor<?xbf16> to tensor<?xf32>
        %22 = "kir.lane_splat"(%19, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
        %23 = arith.mulf %21, %22 : tensor<?xf32>
        %24 = arith.addf %arg10, %23 fastmath<reassoc> {kir.contract_operands = array<i64: 1>} : tensor<?xf32>
        scf.yield %17, %24 : f32, tensor<?xf32>
      } {kir.reassociate}
      %c2_6 = arith.constant 2 : index
      %dim_7 = memref.dim %arg1, %c2_6 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %c0_8 = arith.constant 0 : index
      %6 = arith.cmpi eq, %dim_7, %c0_8 : index
      %7 = scf.if %6 -> (f32) {
        %cst_9 = arith.constant 0.000000e+00 : f32
        scf.yield %cst_9 : f32
      } else {
        %cst_9 = arith.constant 1.000000e+00 : f32
        %11 = arith.divf %cst_9, %5#0 : f32
        scf.yield %11 : f32
      }
      %8 = "kir.lane_splat"(%7, %arg2) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %9 = arith.mulf %5#1, %8 : tensor<?xf32>
      %10 = arith.truncf %9 : tensor<?xf32> to tensor<?xbf16>
      "kir.slice_write"(%10, %arg3, %arg5, %arg6, %arg7) <{axis = 3 : i64}> : (tensor<?xbf16>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> ()
    return
  }
}
