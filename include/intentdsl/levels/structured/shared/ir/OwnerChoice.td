include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

// Some decision modes share their spelling with hyphenated candidate IDs.
class OwnerChoiceMode<EnumAttrInfo mode> : EnumParameter<mode> {
  let parser = [{[&]() -> ::mlir::FailureOr<}] # mode.cppType # [{> {
    auto loc = $_parser.getCurrentLocation();
    std::string spelling;
    if (::mlir::failed($_parser.parseKeywordOrString(&spelling)))
      return ::mlir::failure();
    if (auto value = }] # mode.cppNamespace # "::" # mode.stringToSymbolFnName #
      [{(spelling))
      return *value;
    $_parser.emitError(loc) << "unknown owner mode " << spelling;
    return ::mlir::failure();
  }()}];
  let printer = "$_printer.printKeywordOrString(" # mode.cppNamespace # "::" #
                mode.symbolToStringFnName # "($_self))";
}

// Every owner decision names its mode explicitly. The owning dialect defines
// the alternatives and their payload, including any mode-specific invariants.
class OwnerChoice<Dialect dialect, EnumAttrInfo mode, dag fields>
    : AttrDef<dialect, "OwnerChoice"> {
  let mnemonic = "owner_choice";
  let parameters = !con((ins OwnerChoiceMode<mode>:$mode), fields);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}
