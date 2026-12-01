module {
  func.func @radix_pass_rows(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg4: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg5: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg6: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg7: i32) attributes {kir.abi = "[{\22name\22:\22keys\22,\22dtype\22:\22i32\22,\22dims\22:[\22B\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22values\22,\22dtype\22:\22i32\22,\22dims\22:[\22B\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22hist\22,\22dtype\22:\22i32\22,\22dims\22:[\22B\22,256],\22direction\22:\22InOut\22},{\22name\22:\22cursors\22,\22dtype\22:\22i32\22,\22dims\22:[\22B\22,256],\22direction\22:\22InOut\22},{\22name\22:\22offsets\22,\22dtype\22:\22i32\22,\22dims\22:[\22B\22,257],\22direction\22:\22Out\22},{\22name\22:\22out_keys\22,\22dtype\22:\22i32\22,\22dims\22:[\22B\22,\22N\22],\22direction\22:\22Out\22},{\22name\22:\22out_values\22,\22dtype\22:\22i32\22,\22dims\22:[\22B\22,\22N\22],\22direction\22:\22Out\22},{\22name\22:\22divisor\22,\22dtype\22:\22i32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]"} {
    "kir.owner_space"(%arg0) <{axes = array<i64: 0>}> ({
    ^bb0(%arg8: index):
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %dim = memref.dim %arg2, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
      %c1_0 = arith.constant 1 : index
      scf.for %arg9 = %c0 to %dim step %c1_0 {
        %c0_i32_13 = arith.constant 0 : i32
        memref.store %c0_i32_13, %arg2[%arg8, %arg9] : memref<?x?xi32, strided<[?, ?], offset: ?>>
      }
      %c0_1 = arith.constant 0 : index
      %c1_2 = arith.constant 1 : index
      %dim_3 = memref.dim %arg0, %c1_2 : memref<?x?xi32, strided<[?, ?], offset: ?>>
      %c1_4 = arith.constant 1 : index
      scf.for %arg9 = %c0_1 to %dim_3 step %c1_4 {
        %1 = memref.load %arg0[%arg8, %arg9] : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %2 = arith.floordivsi %1, %arg7 : i32
        %c256_i32 = arith.constant 256 : i32
        %3 = arith.remsi %2, %c256_i32 : i32
        %4 = arith.index_cast %3 : i32 to index
        %5 = memref.load %arg2[%arg8, %4] : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %c1_i32 = arith.constant 1 : i32
        %6 = arith.addi %5, %c1_i32 : i32
        memref.store %6, %arg2[%arg8, %4] : memref<?x?xi32, strided<[?, ?], offset: ?>>
      }
      %c0_i32 = arith.constant 0 : i32
      %c0_5 = arith.constant 0 : index
      %c1_6 = arith.constant 1 : index
      %dim_7 = memref.dim %arg2, %c1_6 : memref<?x?xi32, strided<[?, ?], offset: ?>>
      %c1_8 = arith.constant 1 : index
      %0 = scf.for %arg9 = %c0_5 to %dim_7 step %c1_8 iter_args(%arg10 = %c0_i32) -> (i32) {
        %1 = memref.load %arg2[%arg8, %arg9] : memref<?x?xi32, strided<[?, ?], offset: ?>>
        memref.store %arg10, %arg4[%arg8, %arg9] : memref<?x?xi32, strided<[?, ?], offset: ?>>
        memref.store %arg10, %arg3[%arg8, %arg9] : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %2 = arith.addi %arg10, %1 : i32
        scf.yield %2 : i32
      }
      %c256 = arith.constant 256 : index
      memref.store %0, %arg4[%arg8, %c256] : memref<?x?xi32, strided<[?, ?], offset: ?>>
      %c0_9 = arith.constant 0 : index
      %c1_10 = arith.constant 1 : index
      %dim_11 = memref.dim %arg0, %c1_10 : memref<?x?xi32, strided<[?, ?], offset: ?>>
      %c1_12 = arith.constant 1 : index
      scf.for %arg9 = %c0_9 to %dim_11 step %c1_12 {
        %1 = memref.load %arg0[%arg8, %arg9] : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %2 = memref.load %arg1[%arg8, %arg9] : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %3 = arith.floordivsi %1, %arg7 : i32
        %c256_i32 = arith.constant 256 : i32
        %4 = arith.remsi %3, %c256_i32 : i32
        %5 = arith.index_cast %4 : i32 to index
        %6 = memref.load %arg3[%arg8, %5] : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %c1_i32 = arith.constant 1 : i32
        %7 = arith.addi %6, %c1_i32 : i32
        memref.store %7, %arg3[%arg8, %5] : memref<?x?xi32, strided<[?, ?], offset: ?>>
        %8 = arith.index_cast %6 : i32 to index
        memref.store %1, %arg5[%arg8, %8] : memref<?x?xi32, strided<[?, ?], offset: ?>>
        memref.store %2, %arg6[%arg8, %8] : memref<?x?xi32, strided<[?, ?], offset: ?>>
      }
      "kir.end"() : () -> ()
    }) : (memref<?x?xi32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
