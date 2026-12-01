module {
  func.func @dynamic_loop_kernel(%arg0: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg1: memref<?xi32, strided<[?], offset: ?>>, %arg2: memref<?xf32, strided<[?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22x\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22lengths\22,\22dtype\22:\22i32\22,\22dims\22:[\22M\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22],\22direction\22:\22Out\22}]"} {
    "kir.owner_space"(%arg0) <{axes = array<i64: 0>}> ({
    ^bb0(%arg3: index):
      %0 = memref.load %arg1[%arg3] : memref<?xi32, strided<[?], offset: ?>>
      %1 = arith.index_cast %0 : i32 to index
      %cst = arith.constant 0.000000e+00 : f32
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %2 = scf.for %arg4 = %c0 to %1 step %c1 iter_args(%arg5 = %cst) -> (f32) {
        %3 = memref.load %arg0[%arg3, %arg4] : memref<?x?xf32, strided<[?, ?], offset: ?>>
        %4 = arith.addf %arg5, %3 : f32
        scf.yield %4 : f32
      }
      memref.store %2, %arg2[%arg3] : memref<?xf32, strided<[?], offset: ?>>
      "kir.end"() : () -> ()
    }) : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
