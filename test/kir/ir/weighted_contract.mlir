module { func.func @attend(%v0: memref<?x?xf32, strided<[?, ?], offset: ?>>, %v1: memref<?x?xf32, strided<[?, ?], offset: ?>>, %v2: memref<?x?xf32, strided<[?, ?], offset: ?>>, %v3: memref<?xf32, strided<[?], offset: ?>>, %v4: memref<?x?xf32, strided<[?, ?], offset: ?>>, %v5: f32) attributes {kir.structured, kir.abi = "[{\"name\":\"q\",\"dtype\":\"f32\",\"dims\":[\"M\",\"D\"],\"direction\":\"In\"},{\"name\":\"k\",\"dtype\":\"f32\",\"dims\":[\"K\",\"D\"],\"direction\":\"In\"},{\"name\":\"v\",\"dtype\":\"f32\",\"dims\":[\"K\",\"V\"],\"direction\":\"In\"},{\"name\":\"bias\",\"dtype\":\"f32\",\"dims\":[\"K\"],\"direction\":\"In\"},{\"name\":\"y\",\"dtype\":\"f32\",\"dims\":[\"M\",\"V\"],\"direction\":\"Out\"},{\"name\":\"scale\",\"dtype\":\"f32\",\"dims\":[],\"direction\":\"Scalar\"}]"} {
%v6 = "kir.view_load"(%v0) {layout = "aa"} : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?x?xf32>
%v7 = "kir.view_load"(%v1) {layout = "aa"} : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?x?xf32>
%v8 = "kir.transpose"(%v7) {axes = array<i64: 1, 0>} : (tensor<?x?xf32>) -> tensor<?x?xf32>
%v9 = "kir.tensor_contract"(%v6, %v8) {axes_lhs = array<i64: 1>, axes_rhs = array<i64: 0>, batch_lhs = array<i64>, batch_rhs = array<i64>, acc = f32} : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
%v10 = "kir.map"(%v9, %v5) {opcode = "mul"} : (tensor<?x?xf32>, f32) -> tensor<?x?xf32>
%v11 = "kir.view_load"(%v3) {layout = "a"} : (memref<?xf32, strided<[?], offset: ?>>) -> tensor<?xf32>
%v12 = "kir.map"(%v10, %v11) {opcode = "add"} : (tensor<?x?xf32>, tensor<?xf32>) -> tensor<?x?xf32>
%v13 = "kir.constant"() {value = 0xff800000 : f32} : () -> f32
%q = "kir.axis_indices"(%v12) {axis = 0 : i64} : (tensor<?x?xf32>) -> tensor<?x?xindex>
%k = "kir.axis_indices"(%v12) {axis = 1 : i64} : (tensor<?x?xf32>) -> tensor<?x?xindex>
%live = "kir.map"(%q,%k) {opcode = "ge"} : (tensor<?x?xindex>,tensor<?x?xindex>) -> tensor<?x?xi1>
%masked = "kir.map"(%live,%v12,%v13) {opcode = "select"} : (tensor<?x?xi1>,tensor<?x?xf32>,f32) -> tensor<?x?xf32>
%v17 = "kir.reduce"(%masked, %v13) ({
^bb0(%v14: f32, %v15: f32):
%v16 = "kir.map"(%v14, %v15) {opcode = "maximum"} : (f32, f32) -> f32
"kir.yield"(%v16) : (f32) -> ()
}) {axis = 1 : i64} : (tensor<?x?xf32>, f32) -> tensor<?xf32>
%v18 = "kir.slice"(%v17) {layout = "an"} : (tensor<?xf32>) -> tensor<?x1xf32>
%v19 = "kir.map"(%masked, %v18) {opcode = "sub"} : (tensor<?x?xf32>, tensor<?x1xf32>) -> tensor<?x?xf32>
%v20 = "kir.map"(%v19) {opcode = "exp"} : (tensor<?x?xf32>) -> tensor<?x?xf32>
%v21 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v25 = "kir.reduce"(%v20, %v21) ({
^bb0(%v22: f32, %v23: f32):
%v24 = "kir.map"(%v22, %v23) {opcode = "add"} : (f32, f32) -> f32
"kir.yield"(%v24) : (f32) -> ()
}) {axis = 1 : i64} : (tensor<?x?xf32>, f32) -> tensor<?xf32>
%v26 = "kir.slice"(%v25) {layout = "an"} : (tensor<?xf32>) -> tensor<?x1xf32>
%v27 = "kir.map"(%v20, %v26) {opcode = "fdiv"} : (tensor<?x?xf32>, tensor<?x1xf32>) -> tensor<?x?xf32>
%v28 = "kir.view_load"(%v2) {layout = "aa"} : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?x?xf32>
%v29 = "kir.tensor_contract"(%v27, %v28) {axes_lhs = array<i64: 1>, axes_rhs = array<i64: 0>, batch_lhs = array<i64>, batch_rhs = array<i64>, acc = f32} : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
"kir.view_store"(%v4, %v29) {layout = "aa"} : (memref<?x?xf32, strided<[?, ?], offset: ?>>, tensor<?x?xf32>) -> ()
return
} }
