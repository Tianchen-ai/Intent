module { func.func @flash_attention(%v0: memref<?x?xf32, strided<[?, ?], offset: ?>>, %v1: memref<?x?xf32, strided<[?, ?], offset: ?>>, %v2: memref<?x?xf32, strided<[?, ?], offset: ?>>, %v3: memref<?x?xf32, strided<[?, ?], offset: ?>>, %v4: f32) attributes {kir.structured, kir.abi = "[{\"name\":\"q\",\"dtype\":\"f32\",\"dims\":[\"Q\",\"D\"],\"direction\":\"In\"},{\"name\":\"k\",\"dtype\":\"f32\",\"dims\":[\"K\",\"D\"],\"direction\":\"In\"},{\"name\":\"v\",\"dtype\":\"f32\",\"dims\":[\"K\",\"V\"],\"direction\":\"In\"},{\"name\":\"y\",\"dtype\":\"f32\",\"dims\":[\"Q\",\"V\"],\"direction\":\"Out\"},{\"name\":\"scale\",\"dtype\":\"f32\",\"dims\":[],\"direction\":\"Scalar\"}]"} {
%v5 = "kir.dim"(%v3) {axis = 0 : i64} : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> index
%v6 = "kir.dim"(%v3) {axis = 1 : i64} : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> index
%v7 = "kir.pack"(%v5, %v6) : (index, index) -> tuple<index, index>
%v8 = "kir.project"(%v7) {key = 0 : i64} : (tuple<index, index>) -> index
%v9 = "kir.project"(%v7) {key = 1 : i64} : (tuple<index, index>) -> index
%v10 = "kir.constant"() {value = 0x7f800000 : f32} : () -> f32
%v11 = "kir.map"(%v10) {opcode = "negate"} : (f32) -> f32
%v12 = "kir.full"(%v11, %v8) : (f32, index) -> tensor<?xf32>
%v13 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v14 = "kir.full"(%v13, %v8) : (f32, index) -> tensor<?xf32>
%v15 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v16 = "kir.full"(%v15, %v8, %v9) : (f32, index, index) -> tensor<?x?xf32>
%v17 = "kir.pack"(%v12, %v14, %v16) {names = ["peak", "mass", "numerator"]} : (tensor<?xf32>, tensor<?xf32>, tensor<?x?xf32>) -> !kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>
%v18 = "kir.view_load"(%v1) {layout = "aa"} : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?x?xf32>
%v19 = "kir.view_load"(%v2) {layout = "aa"} : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?x?xf32>
%v20 = "kir.view_load"(%v0) {layout = "aa"} : (memref<?x?xf32, strided<[?, ?], offset: ?>>) -> tensor<?x?xf32>
%v77 = "kir.region_fold"(%v18, %v19, %v20, %v4, %v17) ({
^bb0(%v21: tensor<?x?xf32>, %v22: tensor<?x?xf32>, %v23: tensor<?x?xf32>, %v24: f32):
%v25 = "kir.transpose"(%v21) {axes = array<i64: 1, 0>} : (tensor<?x?xf32>) -> tensor<?x?xf32>
%v26 = "kir.tensor_contract"(%v23, %v25) {axes_lhs = array<i64: 1>, axes_rhs = array<i64: 0>, batch_lhs = array<i64>, batch_rhs = array<i64>, acc = f32} : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
%v27 = "kir.map"(%v26, %v24) {opcode = "mul"} : (tensor<?x?xf32>, f32) -> tensor<?x?xf32>
%v28 = "kir.constant"() {value = 0xff800000 : f32} : () -> f32
%v32 = "kir.reduce"(%v27, %v28) ({
^bb0(%v29: f32, %v30: f32):
%v31 = "kir.map"(%v29, %v30) {opcode = "maximum"} : (f32, f32) -> f32
"kir.yield"(%v31) : (f32) -> ()
}) {axis = 1 : i64} : (tensor<?x?xf32>, f32) -> tensor<?xf32>
%v33 = "kir.slice"(%v32) {layout = "an"} : (tensor<?xf32>) -> tensor<?x1xf32>
%v34 = "kir.map"(%v27, %v33) {opcode = "sub"} : (tensor<?x?xf32>, tensor<?x1xf32>) -> tensor<?x?xf32>
%v35 = "kir.map"(%v34) {opcode = "exp"} : (tensor<?x?xf32>) -> tensor<?x?xf32>
%v36 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v40 = "kir.reduce"(%v35, %v36) ({
^bb0(%v37: f32, %v38: f32):
%v39 = "kir.map"(%v37, %v38) {opcode = "add"} : (f32, f32) -> f32
"kir.yield"(%v39) : (f32) -> ()
}) {axis = 1 : i64} : (tensor<?x?xf32>, f32) -> tensor<?xf32>
%v41 = "kir.tensor_contract"(%v35, %v22) {axes_lhs = array<i64: 1>, axes_rhs = array<i64: 0>, batch_lhs = array<i64>, batch_rhs = array<i64>, acc = f32} : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
%v42 = "kir.pack"(%v32, %v40, %v41) {names = ["peak", "mass", "numerator"]} : (tensor<?xf32>, tensor<?xf32>, tensor<?x?xf32>) -> !kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>
"kir.yield"(%v42) : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> ()
}, {
^bb0(%v43: !kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>, %v44: !kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>):
%v45 = "kir.project"(%v43) {key = "peak"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?xf32>
%v46 = "kir.project"(%v44) {key = "peak"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?xf32>
%v47 = "kir.map"(%v45, %v46) {opcode = "maximum"} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
%v48 = "kir.project"(%v43) {key = "mass"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?xf32>
%v49 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v50 = "kir.map"(%v48, %v49) {opcode = "gt"} : (tensor<?xf32>, f32) -> tensor<?xi1>
%v51 = "kir.project"(%v43) {key = "peak"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?xf32>
%v52 = "kir.map"(%v51, %v47) {opcode = "sub"} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
%v53 = "kir.map"(%v52) {opcode = "exp"} : (tensor<?xf32>) -> tensor<?xf32>
%v54 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v55 = "kir.map"(%v50, %v53, %v54) {opcode = "select"} : (tensor<?xi1>, tensor<?xf32>, f32) -> tensor<?xf32>
%v56 = "kir.project"(%v44) {key = "mass"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?xf32>
%v57 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v58 = "kir.map"(%v56, %v57) {opcode = "gt"} : (tensor<?xf32>, f32) -> tensor<?xi1>
%v59 = "kir.project"(%v44) {key = "peak"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?xf32>
%v60 = "kir.map"(%v59, %v47) {opcode = "sub"} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
%v61 = "kir.map"(%v60) {opcode = "exp"} : (tensor<?xf32>) -> tensor<?xf32>
%v62 = "kir.constant"() {value = 0.0 : f32} : () -> f32
%v63 = "kir.map"(%v58, %v61, %v62) {opcode = "select"} : (tensor<?xi1>, tensor<?xf32>, f32) -> tensor<?xf32>
%v64 = "kir.project"(%v43) {key = "mass"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?xf32>
%v65 = "kir.map"(%v55, %v64) {opcode = "mul"} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
%v66 = "kir.project"(%v44) {key = "mass"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?xf32>
%v67 = "kir.map"(%v63, %v66) {opcode = "mul"} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
%v68 = "kir.map"(%v65, %v67) {opcode = "add"} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
%v69 = "kir.slice"(%v55) {layout = "an"} : (tensor<?xf32>) -> tensor<?x1xf32>
%v70 = "kir.project"(%v43) {key = "numerator"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?x?xf32>
%v71 = "kir.map"(%v69, %v70) {opcode = "mul"} : (tensor<?x1xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
%v72 = "kir.slice"(%v63) {layout = "an"} : (tensor<?xf32>) -> tensor<?x1xf32>
%v73 = "kir.project"(%v44) {key = "numerator"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?x?xf32>
%v74 = "kir.map"(%v72, %v73) {opcode = "mul"} : (tensor<?x1xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
%v75 = "kir.map"(%v71, %v74) {opcode = "add"} : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
%v76 = "kir.pack"(%v47, %v68, %v75) {names = ["peak", "mass", "numerator"]} : (tensor<?xf32>, tensor<?xf32>, tensor<?x?xf32>) -> !kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>
"kir.yield"(%v76) : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> ()
}) {axis = 0 : i64, sources = 2 : i64} : (tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>, f32, !kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> !kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>
%v78 = "kir.project"(%v77) {key = "numerator"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?x?xf32>
%v79 = "kir.project"(%v77) {key = "mass"} : (!kir.record<{"mass" = tensor<?xf32>, "numerator" = tensor<?x?xf32>, "peak" = tensor<?xf32>}>) -> tensor<?xf32>
%v80 = "kir.slice"(%v79) {layout = "an"} : (tensor<?xf32>) -> tensor<?x1xf32>
%v81 = "kir.map"(%v78, %v80) {opcode = "fdiv"} : (tensor<?x?xf32>, tensor<?x1xf32>) -> tensor<?x?xf32>
"kir.view_store"(%v3, %v81) {layout = "aa"} : (memref<?x?xf32, strided<[?, ?], offset: ?>>, tensor<?x?xf32>) -> ()
return
} }
