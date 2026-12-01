module {
  func.func @cross_entropy(%arg0: memref<?x?xbf16, strided<[?, ?], offset: ?>>, %arg1: memref<?xi32, strided<[?], offset: ?>>, %arg2: memref<?xf32, strided<[?], offset: ?>>, %arg3: memref<?xf32, strided<[?], offset: ?>>, %arg4: memref<?x?xbf16, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22logits\22,\22dtype\22:\22bf16\22,\22dims\22:[\22M\22,\22V\22],\22direction\22:\22In\22},{\22name\22:\22targets\22,\22dtype\22:\22i32\22,\22dims\22:[\22M\22],\22direction\22:\22In\22},{\22name\22:\22grad_loss\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22],\22direction\22:\22In\22},{\22name\22:\22loss\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22],\22direction\22:\22Out\22},{\22name\22:\22grad_logits\22,\22dtype\22:\22bf16\22,\22dims\22:[\22M\22,\22V\22],\22direction\22:\22Out\22}]", kir.normalization = "online-eligible"} {
    "kir.owner_space"(%arg0) <{axes = array<i64: 0>}> ({
    ^bb0(%arg5: index):
      %0 = memref.load %arg1[%arg5] : memref<?xi32, strided<[?], offset: ?>>
      %1 = arith.index_cast %0 : i32 to index
      %2 = memref.load %arg0[%arg5, %1] : memref<?x?xbf16, strided<[?, ?], offset: ?>>
      %3 = arith.extf %2 : bf16 to f32
      %cst = arith.constant 0xFF800000 : f32
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %dim = memref.dim %arg0, %c1 : memref<?x?xbf16, strided<[?, ?], offset: ?>>
      %c1_0 = arith.constant 1 : index
      %4 = scf.for %arg6 = %c0 to %dim step %c1_0 iter_args(%arg7 = %cst) -> (f32) {
        %11 = memref.load %arg0[%arg5, %arg6] : memref<?x?xbf16, strided<[?, ?], offset: ?>>
        %12 = arith.extf %11 : bf16 to f32
        %13 = arith.maxnumf %arg7, %12 fastmath<reassoc> : f32
        scf.yield %13 : f32
      } {kir.reassociate}
      %cst_1 = arith.constant 0.000000e+00 : f32
      %c0_2 = arith.constant 0 : index
      %c1_3 = arith.constant 1 : index
      %dim_4 = memref.dim %arg0, %c1_3 : memref<?x?xbf16, strided<[?, ?], offset: ?>>
      %c1_5 = arith.constant 1 : index
      %5 = scf.for %arg6 = %c0_2 to %dim_4 step %c1_5 iter_args(%arg7 = %cst_1) -> (f32) {
        %11 = memref.load %arg0[%arg5, %arg6] : memref<?x?xbf16, strided<[?, ?], offset: ?>>
        %12 = arith.extf %11 : bf16 to f32
        %13 = arith.subf %12, %4 : f32
        %14 = math.exp %13 : f32
        %15 = arith.addf %arg7, %14 fastmath<reassoc> : f32
        scf.yield %15 : f32
      } {kir.reassociate}
      %6 = math.log %5 : f32
      %7 = arith.addf %4, %6 : f32
      %8 = arith.subf %7, %3 : f32
      memref.store %8, %arg3[%arg5] : memref<?xf32, strided<[?], offset: ?>>
      %9 = memref.load %arg2[%arg5] : memref<?xf32, strided<[?], offset: ?>>
      %cst_6 = arith.constant 1.000000e+00 : f32
      %10 = arith.divf %cst_6, %5 : f32
      %c0_7 = arith.constant 0 : index
      %c1_8 = arith.constant 1 : index
      %dim_9 = memref.dim %arg0, %c1_8 : memref<?x?xbf16, strided<[?, ?], offset: ?>>
      %c1_10 = arith.constant 1 : index
      scf.for %arg6 = %c0_7 to %dim_9 step %c1_10 {
        %11 = memref.load %arg0[%arg5, %arg6] : memref<?x?xbf16, strided<[?, ?], offset: ?>>
        %12 = arith.extf %11 : bf16 to f32
        %13 = arith.subf %12, %4 : f32
        %14 = math.exp %13 : f32
        %15 = arith.mulf %14, %10 : f32
        %16 = arith.cmpi eq, %arg6, %1 : index
        %17 = scf.if %16 -> (f32) {
          %cst_11 = arith.constant 1.000000e+00 : f32
          %20 = arith.subf %15, %cst_11 : f32
          scf.yield %20 : f32
        } else {
          scf.yield %15 : f32
        }
        %18 = arith.mulf %17, %9 : f32
        %19 = arith.truncf %18 : f32 to bf16
        memref.store %19, %arg4[%arg5, %arg6] : memref<?x?xbf16, strided<[?, ?], offset: ?>>
      }
      "kir.end"() : () -> ()
    }) : (memref<?x?xbf16, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
