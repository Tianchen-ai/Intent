module {
  func.func @retention_recurrence(%arg0: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg1: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg2: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg3: memref<?xf32, strided<[?], offset: ?>>, %arg4: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %arg5: memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>, %arg6: f32) attributes {kir.abi = "[{\22name\22:\22q\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22T\22,\22H\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22k\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22T\22,\22H\22,\22K\22],\22direction\22:\22In\22},{\22name\22:\22v\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22T\22,\22H\22,\22V\22],\22direction\22:\22In\22},{\22name\22:\22gamma\22,\22dtype\22:\22f32\22,\22dims\22:[\22H\22],\22direction\22:\22In\22},{\22name\22:\22out\22,\22dtype\22:\22bf16\22,\22dims\22:[\22B\22,\22T\22,\22H\22,\22V\22],\22direction\22:\22Out\22},{\22name\22:\22final\22,\22dtype\22:\22f32\22,\22dims\22:[\22B\22,\22H\22,\22K\22,\22V\22],\22direction\22:\22Out\22},{\22name\22:\22scale\22,\22dtype\22:\22f32\22,\22dims\22:[],\22direction\22:\22Scalar\22}]"} {
    "kir.owner_space"(%arg2, %arg2, %arg2) <{axes = array<i64: 0, 2, 3>}> ({
    ^bb0(%arg7: index, %arg8: index, %arg9: index):
      %0 = memref.load %arg3[%arg8] : memref<?xf32, strided<[?], offset: ?>>
      %cst = arith.constant 0.000000e+00 : f32
      %1 = "kir.lane_splat"(%cst, %arg1) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %dim = memref.dim %arg2, %c1 : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
      %c1_0 = arith.constant 1 : index
      %2 = scf.for %arg10 = %c0 to %dim step %c1_0 iter_args(%arg11 = %1) -> (tensor<?xf32>) {
        %3 = "kir.slice_read"(%arg1, %arg7, %arg10, %arg8) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %4 = arith.extf %3 : tensor<?xbf16> to tensor<?xf32>
        %5 = "kir.slice_read"(%arg0, %arg7, %arg10, %arg8) <{axis = 3 : i64}> : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> tensor<?xbf16>
        %6 = arith.extf %5 : tensor<?xbf16> to tensor<?xf32>
        %7 = "kir.lane_splat"(%arg6, %arg0) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
        %8 = arith.mulf %6, %7 : tensor<?xf32>
        %9 = memref.load %arg2[%arg7, %arg10, %arg8, %arg9] : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
        %10 = arith.extf %9 : bf16 to f32
        %11 = "kir.lane_splat"(%0, %arg1) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
        %12 = arith.mulf %arg11, %11 : tensor<?xf32>
        %13 = "kir.lane_splat"(%10, %arg1) <{axis = 3 : i64}> : (f32, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?xf32>
        %14 = arith.mulf %4, %13 : tensor<?xf32>
        %15 = arith.addf %12, %14 {kir.contract_operands = array<i64: 0, 1>} : tensor<?xf32>
        %16 = arith.mulf %8, %15 : tensor<?xf32>
        %17 = "kir.lane_sum"(%16) {fastmath = #arith.fastmath<reassoc>} : (tensor<?xf32>) -> f32
        %18 = arith.truncf %17 : f32 to bf16
        memref.store %18, %arg4[%arg7, %arg10, %arg8, %arg9] : memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>
        scf.yield %15 : tensor<?xf32>
      }
      "kir.slice_write"(%2, %arg5, %arg7, %arg8, %arg9) <{axis = 2 : i64}> : (tensor<?xf32>, memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>, index, index, index) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> ()
    return
  }
}
