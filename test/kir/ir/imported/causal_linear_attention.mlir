module {
  func.func @causal_linear_attention(%arg0: memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, %arg1: memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, %arg2: memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, %arg3: memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, %arg4: memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22q\22,\22dtype\22:\22f32\22,\22dims\22:[\22B\22,\22S\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22k\22,\22dtype\22:\22f32\22,\22dims\22:[\22B\22,\22S\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22v\22,\22dtype\22:\22f32\22,\22dims\22:[\22B\22,\22S\22,\22V\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f32\22,\22dims\22:[\22B\22,\22S\22,\22V\22],\22direction\22:\22Out\22},{\22name\22:\22final\22,\22dtype\22:\22f32\22,\22dims\22:[\22B\22,\22K\22,\22V\22],\22direction\22:\22Out\22}]"} {
    "kir.owner_space"(%arg0, %arg2) <{axes = array<i64: 0, 2>}> ({
    ^bb0(%arg5: index, %arg6: index):
      %cst = arith.constant 0.000000e+00 : f32
      %0 = "kir.lane_splat"(%cst, %arg0) <{axis = 2 : i64}> : (f32, memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %dim = memref.dim %arg0, %c1 : memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>
      %c1_0 = arith.constant 1 : index
      %1 = scf.for %arg7 = %c0 to %dim step %c1_0 iter_args(%arg8 = %0) -> (tensor<?xf32>) {
        %2 = "kir.slice_read"(%arg1, %arg5, %arg7) <{axis = 2 : i64}> : (memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, index, index) -> tensor<?xf32>
        %3 = memref.load %arg2[%arg5, %arg7, %arg6] : memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>
        %4 = "kir.lane_splat"(%3, %arg1) <{axis = 2 : i64}> : (f32, memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>) -> tensor<?xf32>
        %5 = arith.mulf %2, %4 : tensor<?xf32>
        %6 = arith.addf %arg8, %5 {kir.contract_operands = array<i64: 1>} : tensor<?xf32>
        %7 = "kir.slice_read"(%arg0, %arg5, %arg7) <{axis = 2 : i64}> : (memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, index, index) -> tensor<?xf32>
        %8 = arith.mulf %7, %6 : tensor<?xf32>
        %9 = "kir.lane_sum"(%8) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        memref.store %9, %arg3[%arg5, %arg7, %arg6] : memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>
        scf.yield %6 : tensor<?xf32>
      }
      "kir.slice_write"(%1, %arg4, %arg5, %arg6) <{axis = 1 : i64}> : (tensor<?xf32>, memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, index, index) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>) -> ()
    return
  }
}
