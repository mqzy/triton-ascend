/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "ascend/include/DynamicCVPipeline/SplitDataflow/FoldSingletonExtract.h"

#include "llvm/Support/Debug.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

static constexpr const char *DEBUG_TYPE = "FoldSingletonExtract";
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")

using namespace mlir;

namespace {

/// Fold `tensor.extract` of a single-element elementwise op back to a scalar
/// op.  The CV split can keep a loop-carried scalar as
/// `tensor.insert -> elementwise arith : tensor<1xT> -> tensor.extract`; the
/// CUBE side cannot execute the tensor op and the extract is later lowered
/// into a workspace round trip, which breaks the loop trip count.  Folding to
/// a scalar lets each scope compute the value locally.
struct FoldExtractOfSingletonElementwise
    : public OpRewritePattern<tensor::ExtractOp> {
  using OpRewritePattern::OpRewritePattern;

  static Value getSingletonScalar(Value value, PatternRewriter &rewriter) {
    if (auto cst = value.getDefiningOp<arith::ConstantOp>()) {
      auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
      if (!dense || dense.getNumElements() != 1)
        return Value();
      auto elemTy = cast<ShapedType>(dense.getType()).getElementType();
      auto splat = dyn_cast<TypedAttr>(dense.getSplatValue<Attribute>());
      if (!splat)
        return Value();
      return rewriter.create<arith::ConstantOp>(cst.getLoc(), elemTy, splat)
          .getResult();
    }
    if (auto insert = value.getDefiningOp<tensor::InsertOp>()) {
      if (!isa<RankedTensorType>(insert.getScalar().getType()))
        return insert.getScalar();
    }
    if (auto fill = value.getDefiningOp<linalg::FillOp>()) {
      auto inputs = fill.getDpsInputs();
      if (inputs.size() == 1 && !isa<RankedTensorType>(inputs[0].getType()))
        return inputs[0];
    }
    return Value();
  }

  LogicalResult matchAndRewrite(tensor::ExtractOp extract,
                                PatternRewriter &rewriter) const override {
    auto tensorTy = dyn_cast<RankedTensorType>(extract.getTensor().getType());
    if (!tensorTy || tensorTy.getRank() != 1 || tensorTy.getNumElements() != 1)
      return failure();
    auto indices = extract.getIndices();
    if (indices.size() != 1)
      return failure();
    auto indexCst = indices[0].getDefiningOp<arith::ConstantOp>();
    if (!indexCst || !isa<IntegerAttr>(indexCst.getValue()))
      return failure();

    Operation *producer = extract.getTensor().getDefiningOp();
    if (!producer || producer->getNumRegions() != 0 ||
        producer->getNumResults() != 1 || producer->getNumOperands() == 0 ||
        !isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::AddIOp, arith::SubIOp, arith::MulIOp>(producer))
      return failure();

    SmallVector<Value> scalars;
    for (Value operand : producer->getOperands()) {
      Value scalar = getSingletonScalar(operand, rewriter);
      if (!scalar)
        return failure();
      scalars.push_back(scalar);
    }

    SmallVector<Type, 1> resultTypes{tensorTy.getElementType()};
    OperationState state(extract.getLoc(), producer->getName(), scalars,
                         resultTypes, producer->getAttrs());
    Operation *folded = rewriter.create(state);
    for (NamedAttribute attr : extract->getAttrs()) {
      if (!folded->hasAttr(attr.getName()))
        folded->setAttr(attr.getName(), attr.getValue());
    }
    rewriter.replaceOp(extract, folded->getResults());
    return success();
  }
};

} // namespace

void mlir::triton::FoldSingletonExtractPass::runOnOperation() {
  ModuleOp module = getOperation();
  RewritePatternSet patterns(&getContext());
  patterns.add<FoldExtractOfSingletonElementwise>(&getContext());

  if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
    module.emitError() << "[" << DEBUG_TYPE << "] Failed to fold singleton "
                                         "elementwise extract back to scalar";
    signalPassFailure();
  }
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createFoldSingletonExtractPass() {
  return std::make_unique<FoldSingletonExtractPass>();
}
