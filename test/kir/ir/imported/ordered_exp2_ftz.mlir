module {
  func.func @ordered_exp2_ftz(%arg0: memref<?x?xf32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xf32, strided<[?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22x\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22f32\22,\22dims\22:[\22M\22,\22N\22],\22direction\22:\22Out\22}]"} {
    "kir.owner_space"(%arg0) <{axes = array<i64: 0>}> ({
    ^bb0(%arg2: index):
      %cst = arith.constant 0.000000e+00 : f32
      %0 = "kir.lane_splat"(%cst, %arg0) <{axis = 1 : i64}> : (f32, memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?xf32>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1_0 = arith.constant 1 : index
      %1 = scf.for %arg3 = %c0 to %c1 step %c1_0 iter_args(%arg4 = %0) -> (tensor<?xf32>) {
        %2 = "kir.slice_read"(%arg0, %arg2) <{axis = 1 : i64}> : (memref<?x?xf32, strided<[?, ?], offset: ?>>, index) -> tensor<?xf32>
        %3 = "kir.slice_read"(%arg0, %arg2) <{axis = 1 : i64}> : (memref<?x?xf32, strided<[?, ?], offset: ?>>, index) -> tensor<?xf32>
        %4 = "kir.lane_sum"(%3) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %5 = math.exp2 %4 fastmath<afn> {"denormal-fp-math" = "preserve-sign"} : f32
        %6 = "kir.lane_splat"(%5, %arg0) <{axis = 1 : i64}> : (f32, memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?xf32>
        %7 = arith.mulf %2, %6 : tensor<?xf32>
        %8 = arith.addf %arg4, %7 {kir.contract_operands = array<i64: 1>} : tensor<?xf32>
        scf.yield %8 : tensor<?xf32>
      }
      "kir.slice_write"(%1, %arg1, %arg2) <{axis = 1 : i64}> : (tensor<?xf32>, memref<?x?xf32, strided<[?, ?], offset: ?>>, index) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
    return
  }
}
