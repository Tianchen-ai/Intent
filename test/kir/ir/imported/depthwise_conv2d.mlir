module {
  func.func @depthwise_conv2d(%arg0: memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>, %arg1: memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, %arg2: memref<?xf32, strided<[?], offset: ?>>, %arg3: memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22x\22,\22dtype\22:\22f32\22,\22dims\22:[\22B\22,\22C\22,\22H\22,\22W\22],\22direction\22:\22In\22},{\22name\22:\22weight\22,\22dtype\22:\22f32\22,\22dims\22:[\22C\22,3,3],\22direction\22:\22In\22},{\22name\22:\22bias\22,\22dtype\22:\22f32\22,\22dims\22:[\22C\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f32\22,\22dims\22:[\22B\22,\22C\22,\22H\22,\22W\22],\22direction\22:\22Out\22}]"} {
    "kir.owner_space"(%arg3, %arg3, %arg3, %arg3) <{axes = array<i64: 0, 1, 2, 3>}> ({
    ^bb0(%arg4: index, %arg5: index, %arg6: index, %arg7: index):
      %c2 = arith.constant 2 : index
      %dim = memref.dim %arg0, %c2 : memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>
      %c3 = arith.constant 3 : index
      %dim_0 = memref.dim %arg0, %c3 : memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>
      %cst = arith.constant 0.000000e+00 : f32
      %c0 = arith.constant 0 : index
      %c9 = arith.constant 9 : index
      %c1 = arith.constant 1 : index
      %0 = scf.for %arg8 = %c0 to %c9 step %c1 iter_args(%arg9 = %cst) -> (f32) {
        %c3_1 = arith.constant 3 : index
        %3 = arith.floordivsi %arg8, %c3_1 : index
        %c3_2 = arith.constant 3 : index
        %4 = arith.remsi %arg8, %c3_2 : index
        %5 = arith.addi %arg6, %3 : index
        %6 = arith.addi %arg7, %4 : index
        %c1_3 = arith.constant 1 : index
        %7 = arith.cmpi sge, %5, %c1_3 : index
        %8 = scf.if %7 -> (index) {
          %c1_6 = arith.constant 1 : index
          scf.yield %c1_6 : index
        } else {
          %c0_6 = arith.constant 0 : index
          scf.yield %c0_6 : index
        }
        %9 = arith.cmpi sle, %5, %dim : index
        %10 = scf.if %9 -> (index) {
          scf.yield %8 : index
        } else {
          %c0_6 = arith.constant 0 : index
          scf.yield %c0_6 : index
        }
        %c1_4 = arith.constant 1 : index
        %11 = arith.cmpi sge, %6, %c1_4 : index
        %12 = scf.if %11 -> (index) {
          scf.yield %10 : index
        } else {
          %c0_6 = arith.constant 0 : index
          scf.yield %c0_6 : index
        }
        %13 = arith.cmpi sle, %6, %dim_0 : index
        %14 = scf.if %13 -> (index) {
          scf.yield %12 : index
        } else {
          %c0_6 = arith.constant 0 : index
          scf.yield %c0_6 : index
        }
        %c1_5 = arith.constant 1 : index
        %15 = arith.cmpi eq, %14, %c1_5 : index
        %16 = scf.if %15 -> (f32) {
          %c1_6 = arith.constant 1 : index
          %20 = arith.subi %5, %c1_6 : index
          %c1_7 = arith.constant 1 : index
          %21 = arith.subi %6, %c1_7 : index
          %22 = memref.load %arg0[%arg4, %arg5, %20, %21] : memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>
          scf.yield %22 : f32
        } else {
          %cst_6 = arith.constant 0.000000e+00 : f32
          scf.yield %cst_6 : f32
        }
        %17 = memref.load %arg1[%arg5, %3, %4] : memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>
        %18 = arith.mulf %16, %17 : f32
        %19 = arith.addf %arg9, %18 fastmath<reassoc> {kir.contract_operands = array<i64: 1>} : f32
        scf.yield %19 : f32
      } {kir.reassociate}
      %1 = memref.load %arg2[%arg5] : memref<?xf32, strided<[?], offset: ?>>
      %2 = arith.addf %0, %1 : f32
      memref.store %2, %arg3[%arg4, %arg5, %arg6, %arg7] : memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>
      "kir.end"() : () -> ()
    }) : (memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>) -> ()
    return
  }
}
