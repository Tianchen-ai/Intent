module {
  func.func @paired_straddling_domain(%arg0: memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>, %arg1: memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>, %arg2: memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22q\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22M_PAD\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22k\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22N\22,\22D\22],\22direction\22:\22In\22},{\22name\22:\22y\22,\22dtype\22:\22f32\22,\22dims\22:[\22B\22,\22M\22,\22D\22],\22direction\22:\22Out\22}]"} {
    "kir.owner_space"(%arg2, %arg2) <{axes = array<i64: 0, 1>}> ({
    ^bb0(%arg3: index, %arg4: index):
      %0 = "kir.slice_read"(%arg0, %arg3, %arg4) <{axis = 2 : i64}> : (memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>, index, index) -> tensor<?xbf16>
      %cst = arith.constant 0.000000e+00 : f32
      %1 = "kir.lane_splat"(%cst, %arg2) <{axis = 2 : i64}> : (f32, memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %dim = memref.dim %arg1, %c1 : memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>
      %c1_0 = arith.constant 1 : index
      %2 = scf.for %arg5 = %c0 to %dim step %c1_0 iter_args(%arg6 = %1) -> (tensor<?xf32>) {
        %3 = "kir.slice_read"(%arg1, %arg3, %arg5) <{axis = 2 : i64}> : (memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>, index, index) -> tensor<?xbf16>
        %4 = arith.extf %0 : tensor<?xbf16> to tensor<?xf32>
        %5 = arith.extf %3 : tensor<?xbf16> to tensor<?xf32>
        %6 = arith.mulf %4, %5 : tensor<?xf32>
        %7 = "kir.lane_sum"(%6) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %8 = arith.truncf %7 : f32 to bf16
        %9 = arith.extf %3 : tensor<?xbf16> to tensor<?xf32>
        %10 = arith.extf %8 : bf16 to f32
        %11 = "kir.lane_splat"(%10, %arg1) <{axis = 2 : i64}> : (f32, memref<?x?x?xbf16, strided<[?, ?, ?], offset: ?>>) -> tensor<?xf32>
        %12 = arith.mulf %9, %11 : tensor<?xf32>
        %13 = arith.addf %arg6, %12 fastmath<reassoc> {kir.contract_operands = array<i64: 1>} : tensor<?xf32>
        scf.yield %13 : tensor<?xf32>
      } {kir.reassociate}
      "kir.slice_write"(%2, %arg2, %arg3, %arg4) <{axis = 2 : i64}> : (tensor<?xf32>, memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, index, index) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>) -> ()
    return
  }
}
