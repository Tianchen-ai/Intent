module { func.func @prefixes(%v0: memref<?xf32, strided<[?], offset: ?>>, %v1: memref<?xf32, strided<[?], offset: ?>>, %v2: memref<1xf32, strided<[?], offset: ?>>) attributes {kir.structured, kir.abi = "[{\"name\":\"x\",\"dtype\":\"f32\",\"dims\":[\"N\"],\"direction\":\"In\"},{\"name\":\"y\",\"dtype\":\"f32\",\"dims\":[\"N\"],\"direction\":\"Out\"},{\"name\":\"total\",\"dtype\":\"f32\",\"dims\":[1],\"direction\":\"Out\"}]"} {
%v3 = "kir.view_load"(%v0) {layout = "a"} : (memref<?xf32, strided<[?], offset: ?>>) -> tensor<?xf32>
%v4 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v5 = "kir.map"(%v4) {opcode = "cast"} : (f32) -> f32
%v15 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v16 = "kir.map"(%v15) {opcode = "cast"} : (f32) -> f32
%v28 = "kir.region_scan"(%v3, %v5, %v16) ({
^bb0(%v6: tensor<?xf32>):
%v7 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v11 = "kir.reduce"(%v6, %v7) ({
^bb0(%v8: f32, %v9: f32):
%v10 = "kir.map"(%v8, %v9) {opcode = "add"} : (f32, f32) -> f32
"kir.yield"(%v10) : (f32) -> ()
}) {axis = 0 : i64} : (tensor<?xf32>, f32) -> f32
"kir.yield"(%v11) : (f32) -> ()
}, {
^bb0(%v12: f32, %v13: f32):
%v14 = "kir.map"(%v12, %v13) {opcode = "add"} : (f32, f32) -> f32
"kir.yield"(%v14) : (f32) -> ()
}, {
^bb0(%v17: f32, %v18: f32):
%v19 = "kir.map"(%v17, %v18) {opcode = "add"} : (f32, f32) -> f32
"kir.yield"(%v19) : (f32) -> ()
}, {
^bb0(%v20: tensor<?xf32>, %v21: f32):
%v22 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v26 = "kir.scan"(%v20, %v22) ({
^bb0(%v23: f32, %v24: f32):
%v25 = "kir.map"(%v23, %v24) {opcode = "add"} : (f32, f32) -> f32
"kir.yield"(%v25) : (f32) -> ()
}) {axis = 0 : i64, inclusive = true, reverse = false} : (tensor<?xf32>, f32) -> tensor<?xf32>
%v27 = "kir.map"(%v26, %v21) {opcode = "add"} : (tensor<?xf32>, f32) -> tensor<?xf32>
"kir.yield"(%v27) : (tensor<?xf32>) -> ()
}) {axis = 0 : i64, sources = 1 : i64} : (tensor<?xf32>, f32, f32) -> tuple<tensor<?xf32>, f32>
%v29 = "kir.project"(%v28) {key = 0 : i64} : (tuple<tensor<?xf32>, f32>) -> tensor<?xf32>
%v30 = "kir.project"(%v28) {key = 1 : i64} : (tuple<tensor<?xf32>, f32>) -> f32
"kir.view_store"(%v1, %v29) {layout = "a"} : (memref<?xf32, strided<[?], offset: ?>>, tensor<?xf32>) -> ()
%v31 = "kir.constant"() {value = 0 : index} : () -> index
"kir.view_store"(%v2, %v30, %v31) {layout = "i"} : (memref<1xf32, strided<[?], offset: ?>>, f32, index) -> ()
return
} }
