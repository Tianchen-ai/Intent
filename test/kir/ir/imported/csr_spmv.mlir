module {
  func.func @csr_spmv(%arg0: memref<?xi32, strided<[?], offset: ?>>, %arg1: memref<?xi32, strided<[?], offset: ?>>, %arg2: memref<?xf32, strided<[?], offset: ?>>, %arg3: memref<?xf32, strided<[?], offset: ?>>, %arg4: memref<?xf32, strided<[?], offset: ?>>) attributes {kir.abi = "[{\22name\22:\22offsets\22,\22dtype\22:\22i32\22,\22dims\22:[32769],\22direction\22:\22In\22},{\22name\22:\22indices\22,\22dtype\22:\22i32\22,\22dims\22:[\22Z\22],\22direction\22:\22In\22},{\22name\22:\22data\22,\22dtype\22:\22f32\22,\22dims\22:[\22Z\22],\22direction\22:\22In\22},{\22name\22:\22x\22,\22dtype\22:\22f32\22,\22dims\22:[32768],\22direction\22:\22In\22},{\22name\22:\22y\22,\22dtype\22:\22f32\22,\22dims\22:[32768],\22direction\22:\22Out\22}]"} {
    "kir.parallel"(%arg4) ({
    ^bb0(%arg5: index):
      %0 = "kir.ordered_sum"(%arg0, %arg5) ({
      ^bb0(%arg6: index, %arg7: index):
        %1 = "kir.member_load"(%arg2, %arg6) : (memref<?xf32, strided<[?], offset: ?>>, index) -> f32
        %2 = "kir.member_load"(%arg1, %arg6) : (memref<?xi32, strided<[?], offset: ?>>, index) -> i32
        %3 = "kir.member_load"(%arg3, %2) : (memref<?xf32, strided<[?], offset: ?>>, i32) -> f32
        %4 = "kir.mul"(%1, %3) {fastmath = #arith.fastmath<reassoc,contract>} : (f32, f32) -> f32
        "kir.term"(%4) : (f32) -> ()
      }) {fastmath = #arith.fastmath<reassoc>} : (memref<?xi32, strided<[?], offset: ?>>, index) -> tensor<?xf32>
      "kir.write"(%arg4, %arg5, %0) : (memref<?xf32, strided<[?], offset: ?>>, index, tensor<?xf32>) -> ()
      "kir.end"() : () -> ()
    }) : (memref<?xf32, strided<[?], offset: ?>>) -> ()
    return
  }
}
