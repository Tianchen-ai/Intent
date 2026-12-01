module { func.func @forward(%v0: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %v1: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %v2: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>, %v3: memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>, %v4: memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>) attributes {kir.structured, kir.abi = "[{\"name\":\"q\",\"dtype\":\"bf16\",\"dims\":[\"B\",\"H\",\"Q\",\"D\"],\"direction\":\"In\"},{\"name\":\"k\",\"dtype\":\"bf16\",\"dims\":[\"B\",\"H\",\"K\",\"D\"],\"direction\":\"In\"},{\"name\":\"v\",\"dtype\":\"bf16\",\"dims\":[\"B\",\"H\",\"K\",\"V\"],\"direction\":\"In\"},{\"name\":\"out\",\"dtype\":\"f32\",\"dims\":[\"B\",\"H\",\"Q\",\"V\"],\"direction\":\"Out\"},{\"name\":\"lse\",\"dtype\":\"f32\",\"dims\":[\"B\",\"H\",\"Q\"],\"direction\":\"Out\"}]"} {
%v5 = "kir.view_load"(%v0) {layout = "aaaa"} : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?x?x?x?xbf16>
%v6 = "kir.view_load"(%v1) {layout = "aaaa"} : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?x?x?x?xbf16>
%v7 = "kir.transpose"(%v6) {axes = array<i64: 0, 1, 3, 2>} : (tensor<?x?x?x?xbf16>) -> tensor<?x?x?x?xbf16>
%v8 = "kir.tensor_contract"(%v5, %v7) {axes_lhs = array<i64: 3>, axes_rhs = array<i64: 2>, batch_lhs = array<i64: 0, 1>, batch_rhs = array<i64: 0, 1>, acc = f32} : (tensor<?x?x?x?xbf16>, tensor<?x?x?x?xbf16>) -> tensor<?x?x?x?xf32>
%v9 = "kir.constant"() {value = 0xff800000 : f32} : () -> f32
%v13 = "kir.reduce"(%v8, %v9) ({
^bb0(%v10: f32, %v11: f32):
%v12 = "kir.map"(%v10, %v11) {opcode = "maximum"} : (f32, f32) -> f32
"kir.yield"(%v12) : (f32) -> ()
}) {axis = 3 : i64} : (tensor<?x?x?x?xf32>, f32) -> tensor<?x?x?xf32>
%v14 = "kir.slice"(%v13) {layout = "aaan"} : (tensor<?x?x?xf32>) -> tensor<?x?x?x1xf32>
%v15 = "kir.map"(%v8, %v14) {opcode = "sub"} : (tensor<?x?x?x?xf32>, tensor<?x?x?x1xf32>) -> tensor<?x?x?x?xf32>
%v16 = "kir.map"(%v15) {opcode = "exp"} : (tensor<?x?x?x?xf32>) -> tensor<?x?x?x?xf32>
%v17 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v21 = "kir.reduce"(%v16, %v17) ({
^bb0(%v18: f32, %v19: f32):
%v20 = "kir.map"(%v18, %v19) {opcode = "add"} : (f32, f32) -> f32
"kir.yield"(%v20) : (f32) -> ()
}) {axis = 3 : i64} : (tensor<?x?x?x?xf32>, f32) -> tensor<?x?x?xf32>
%v22 = "kir.map"(%v21) {opcode = "log"} : (tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
%v23 = "kir.map"(%v13, %v22) {opcode = "add"} : (tensor<?x?x?xf32>, tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
"kir.view_store"(%v4, %v23) {layout = "aaa"} : (memref<?x?x?xf32, strided<[?, ?, ?], offset: ?>>, tensor<?x?x?xf32>) -> ()
%v24 = "kir.slice"(%v21) {layout = "aaan"} : (tensor<?x?x?xf32>) -> tensor<?x?x?x1xf32>
%v25 = "kir.map"(%v16, %v24) {opcode = "fdiv"} : (tensor<?x?x?x?xf32>, tensor<?x?x?x1xf32>) -> tensor<?x?x?x?xf32>
%v26 = "kir.view_load"(%v2) {layout = "aaaa"} : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>>) -> tensor<?x?x?x?xbf16>
%v27 = "kir.tensor_contract"(%v25, %v26) {axes_lhs = array<i64: 3>, axes_rhs = array<i64: 2>, batch_lhs = array<i64: 0, 1>, batch_rhs = array<i64: 0, 1>, acc = f32} : (tensor<?x?x?x?xf32>, tensor<?x?x?x?xbf16>) -> tensor<?x?x?x?xf32>
"kir.view_store"(%v3, %v27) {layout = "aaaa"} : (memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>, tensor<?x?x?x?xf32>) -> ()
return
} }
