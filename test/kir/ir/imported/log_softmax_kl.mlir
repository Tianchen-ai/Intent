module {
  func.func @log_softmax_kl(%arg0: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg3: memref<?xf32, strided<[?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22logits\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22V\22],\22direction\22:\22In\22},{\22name\22:\22target\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22V\22],\22direction\22:\22In\22},{\22name\22:\22log_probs\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22V\22],\22direction\22:\22Out\22},{\22name\22:\22kl\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22],\22direction\22:\22Out\22}]"} {
    "kir.owner_space"(%arg0) <{axes = array<i64: 0>}> ({
    ^bb0(%arg4: index):
      %cst = arith.constant 0xFF800000 : f32
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %dim = memref.dim %arg0, %c1 : memref<?x?xf32, strided<[?, ?], offset: ?>>
      %c1_0 = arith.constant 1 : index
      %0 = scf.for %arg5 = %c0 to %dim step %c1_0 iter_args(%arg6 = %cst) -> (f32) {
        %8 = memref.load %arg0[%arg4, %arg5] : memref<?x?xf32, strided<[?, ?], offset: ?>>
        %9 = arith.maxnumf %arg6, %8 fastmath<reassoc> : f32
        scf.yield %9 : f32
      } {kir.reassociate}
      %cst_1 = arith.constant 0.000000e+00 : f32
      %c0_2 = arith.constant 0 : index
      %c1_3 = arith.constant 1 : index
      %dim_4 = memref.dim %arg0, %c1_3 : memref<?x?xf32, strided<[?, ?], offset: ?>>
      %c1_5 = arith.constant 1 : index
      %1 = scf.for %arg5 = %c0_2 to %dim_4 step %c1_5 iter_args(%arg6 = %cst_1) -> (f32) {
        %8 = memref.load %arg0[%arg4, %arg5] : memref<?x?xf32, strided<[?, ?], offset: ?>>
        %9 = arith.subf %8, %0 : f32
        %10 = math.exp %9 : f32
        %11 = arith.addf %arg6, %10 fastmath<reassoc> : f32
        scf.yield %11 : f32
      } {kir.reassociate}
      %2 = math.log %1 : f32
      %3 = arith.addf %0, %2 : f32
      %4 = "kir.slice_read"(%arg0, %arg4) <{axis = 1 : i64}> : (memref<?x?xf32, strided<[?, ?], offset: ?>>, index) -> tensor<?xf32>
      %5 = "kir.lane_splat"(%3, %arg0) <{axis = 1 : i64}> : (f32, memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?xf32>
      %6 = arith.subf %4, %5 : tensor<?xf32>
      "kir.slice_write"(%6, %arg2, %arg4) <{axis = 1 : i64}> : (tensor<?xf32>, memref<?x?xf32, strided<[?, ?], offset: ?>>, index) -> ()
      %cst_6 = arith.constant 0.000000e+00 : f32
      %c0_7 = arith.constant 0 : index
      %c1_8 = arith.constant 1 : index
      %dim_9 = memref.dim %arg0, %c1_8 : memref<?x?xf32, strided<[?, ?], offset: ?>>
      %c1_10 = arith.constant 1 : index
      %7 = scf.for %arg5 = %c0_7 to %dim_9 step %c1_10 iter_args(%arg6 = %cst_6) -> (f32) {
        %8 = memref.load %arg0[%arg4, %arg5] : memref<?x?xf32, strided<[?, ?], offset: ?>>
        %9 = arith.subf %8, %3 : f32
        %10 = memref.load %arg1[%arg4, %arg5] : memref<?x?xf32, strided<[?, ?], offset: ?>>
        %cst_11 = arith.constant 0.000000e+00 : f32
        %11 = arith.cmpf ogt, %10, %cst_11 : f32
        %12 = scf.if %11 -> (f32) {
          %14 = math.log %10 : f32
          %15 = arith.subf %14, %9 : f32
          %16 = arith.mulf %10, %15 : f32
          scf.yield %16 : f32
        } else {
          %cst_12 = arith.constant 0.000000e+00 : f32
          scf.yield %cst_12 : f32
        }
        %13 = arith.addf %arg6, %12 fastmath<reassoc> : f32
        scf.yield %13 : f32
      } {kir.reassociate}
      memref.store %7, %arg3[%arg4] : memref<?xf32, strided<[?], offset: ?>>
      "kir.end"() : () -> ()
    }) : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
