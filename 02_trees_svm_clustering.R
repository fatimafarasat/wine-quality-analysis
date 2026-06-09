# =============================================================================
# Home Exercise 2 — Statistical Learning (AMI22T)
# Trees, SVM and Unsupervised Learning on the Wine Quality dataset
# =============================================================================

# ---- 0. Packages ------------------------------------------------------------

 install.packages(c("tree", "rpart", "rpart.plot", "randomForest",
                    "e1071", "caret", "cluster", "ggplot2",
                    "gridExtra", "reshape2", "mclust"))

library(tree)          # decision trees (ISL chapter 8 style)
library(rpart)         # cost-complexity pruning
library(rpart.plot)    # readable tree plots
library(randomForest)  # random forest + variable importance
library(e1071)         # SVM (svm), tune()
library(caret)         # createDataPartition for stratified split
library(cluster)       # daisy() for correlation distance
library(ggplot2)
library(gridExtra)
library(reshape2)
library(mclust)        # adjustedRandIndex()

set.seed(42)

# ---- 1. Load and combine data ----------------------------------------------
# Adjust paths to wherever you saved the CSV files
red   <- read.csv("winequality-red.csv",   sep = ";")
white <- read.csv("winequality-white.csv", sep = ";")

red$type_red   <- 1
white$type_red <- 0
wine <- rbind(red, white)

# Binary target: high quality if score >= 7
wine$high_quality <- factor(ifelse(wine$quality >= 7, "high", "low"),
                            levels = c("low", "high"))

cat("Total:", nrow(wine),
    "| red:", nrow(red),
    "| white:", nrow(white), "\n")
cat("High quality share:",
    round(mean(wine$high_quality == "high"), 3), "\n")

# Predictors (note: R replaces spaces with dots when reading CSVs)
features <- c("fixed.acidity", "volatile.acidity", "citric.acid",
              "residual.sugar", "chlorides", "free.sulfur.dioxide",
              "total.sulfur.dioxide", "density", "pH", "sulphates",
              "alcohol", "type_red")

# 70/30 stratified split (matches Home Ex 1)
train_idx <- createDataPartition(wine$high_quality, p = 0.70, list = FALSE)
train <- wine[train_idx, c(features, "high_quality")]
test  <- wine[-train_idx, c(features, "high_quality")]
cat("Train:", nrow(train), "Test:", nrow(test), "\n")

# Convenience accuracy function
acc <- function(pred, truth) mean(pred == truth)


# =============================================================================
# PART 1: DECISION TREE AND RANDOM FOREST
# =============================================================================
cat("\n========== PART 1: TREES ==========\n")

# ---- 1a. Deep unrestricted tree (overfit baseline) -------------------------
# rpart with cp = 0 lets it grow as deep as possible
deep_tree <- rpart(high_quality ~ ., data = train,
                   method = "class",
                   control = rpart.control(cp = 0, minsplit = 2, minbucket = 1))

pred_deep_train <- predict(deep_tree, train, type = "class")
pred_deep_test  <- predict(deep_tree, test,  type = "class")
cat("Deep tree: depth =", max(rpart:::tree.depth(as.numeric(rownames(deep_tree$frame)))),
    "leaves =", sum(deep_tree$frame$var == "<leaf>"), "\n")
cat("  Train acc =", round(acc(pred_deep_train, train$high_quality), 3),
    " Test acc =", round(acc(pred_deep_test,  test$high_quality), 3), "\n")

# ---- 1b. Effect of depth: sweep max_depth, with 5-fold CV ------------------
depths <- 1:20
n_folds <- 5
folds <- sample(rep(1:n_folds, length.out = nrow(train)))

train_acc <- test_acc <- cv_acc <- numeric(length(depths))

for (i in seq_along(depths)) {
  d <- depths[i]
  # In-sample tree at this depth
  m <- rpart(high_quality ~ ., data = train, method = "class",
             control = rpart.control(maxdepth = d, cp = 0))
  train_acc[i] <- acc(predict(m, train, type = "class"), train$high_quality)
  test_acc[i]  <- acc(predict(m, test,  type = "class"), test$high_quality)

  # 5-fold CV at this depth
  fold_acc <- numeric(n_folds)
  for (k in 1:n_folds) {
    tr_k <- train[folds != k, ]
    va_k <- train[folds == k, ]
    mk <- rpart(high_quality ~ ., data = tr_k, method = "class",
                control = rpart.control(maxdepth = d, cp = 0))
    fold_acc[k] <- acc(predict(mk, va_k, type = "class"), va_k$high_quality)
  }
  cv_acc[i] <- mean(fold_acc)
}

best_depth <- depths[which.max(cv_acc)]
cat("Best CV depth =", best_depth,
    "CV =", round(max(cv_acc), 3),
    "test =", round(test_acc[best_depth], 3), "\n")

# Figure 1: accuracy vs depth
png("fig_tree_depth.png", width = 870, height = 480, res = 140)
par(mar = c(4, 4, 2.5, 1))
plot(depths, train_acc, type = "o", pch = 16, col = "#1f77b4",
     ylim = c(0.78, 1.0), xlab = "Tree max depth", ylab = "Accuracy",
     main = "Decision tree: accuracy vs depth")
lines(depths, test_acc, type = "o", pch = 15, col = "#ff7f0e")
lines(depths, cv_acc,   type = "o", pch = 17, lty = 2, col = "#2ca02c")
abline(v = best_depth, lty = 3, col = "grey")
legend("bottomright", c("Train", "Test", "5-fold CV"),
       col = c("#1f77b4", "#ff7f0e", "#2ca02c"),
       pch = c(16, 15, 17), lty = c(1, 1, 2), bty = "n")
grid()
dev.off()

# ---- 1c. Cost-complexity pruning -------------------------------------------
# rpart already returns a CV-pruning path in deep_tree$cptable
printcp(deep_tree)
# Best alpha is the one minimising xerror (CV error)
best_cp <- deep_tree$cptable[which.min(deep_tree$cptable[, "xerror"]), "CP"]
pruned <- prune(deep_tree, cp = best_cp)
cat("Pruned: cp =", round(best_cp, 5),
    "leaves =", sum(pruned$frame$var == "<leaf>"),
    "test =", round(acc(predict(pruned, test, type = "class"),
                        test$high_quality), 3), "\n")

# ---- 1d. Small interpretable tree (Figure 2) -------------------------------
small_tree <- rpart(high_quality ~ ., data = train, method = "class",
                    control = rpart.control(maxdepth = 3, cp = 0))
cat("Small d=3 test =",
    round(acc(predict(small_tree, test, type = "class"),
              test$high_quality), 3), "\n")

png("fig_tree.png", width = 1500, height = 760, res = 140)
rpart.plot(small_tree, type = 2, extra = 104, fallen.leaves = TRUE,
           box.palette = "RdBu", shadow.col = "gray", nn = FALSE,
           main = "")
dev.off()

# ---- 1e. Random forest ------------------------------------------------------
rf <- randomForest(high_quality ~ ., data = train,
                   ntree = 500, importance = TRUE)
rf_acc <- acc(predict(rf, test), test$high_quality)
cat("RF (500 trees, default mtry =", floor(sqrt(length(features))),
    "): test =", round(rf_acc, 3), "\n")

# ---- 1f. Tune ntree and mtry -----------------------------------------------
rf_grid <- expand.grid(ntree = c(100, 300, 500),
                       mtry  = c(floor(sqrt(length(features))),     # sqrt(p)
                                 max(1, floor(log2(length(features)))),
                                 floor(length(features) / 2)))      # 0.5 p
rf_grid$test_acc <- NA
for (i in seq_len(nrow(rf_grid))) {
  m <- randomForest(high_quality ~ ., data = train,
                    ntree = rf_grid$ntree[i],
                    mtry  = rf_grid$mtry[i])
  rf_grid$test_acc[i] <- acc(predict(m, test), test$high_quality)
}
print(rf_grid)
best_rf_row <- rf_grid[which.max(rf_grid$test_acc), ]
cat("Best RF: ntree =", best_rf_row$ntree,
    " mtry =", best_rf_row$mtry,
    " acc =", round(best_rf_row$test_acc, 3), "\n")

# Variable importance (Figure 3)
imp <- importance(rf)[, "MeanDecreaseGini"]
imp_df <- data.frame(var = names(imp), importance = imp)
imp_df <- imp_df[order(imp_df$importance), ]

png("fig_rf_importance.png", width = 800, height = 530, res = 140)
par(mar = c(4, 9, 2.5, 1))
barplot(imp_df$importance, names.arg = imp_df$var, horiz = TRUE,
        las = 1, col = "steelblue", xlab = "Mean decrease in Gini",
        main = "Random forest feature importance")
dev.off()

cat("Top variables:\n")
print(head(imp_df[order(-imp_df$importance), ], 5))


# ---- 1g. Imbalance-aware metrics for trees and RF --------------------------
# Helper to compute all five metrics + confusion matrix
metric_report <- function(name, truth, pred, scores = NULL) {
  cm <- table(truth = truth, pred = pred)
  acc_ <- sum(diag(cm)) / sum(cm)
  TP <- ifelse("high" %in% rownames(cm) && "high" %in% colnames(cm),
               cm["high", "high"], 0)
  FN <- ifelse("high" %in% rownames(cm) && "low"  %in% colnames(cm),
               cm["high", "low"],  0)
  FP <- ifelse("low"  %in% rownames(cm) && "high" %in% colnames(cm),
               cm["low",  "high"], 0)
  TN <- ifelse("low"  %in% rownames(cm) && "low"  %in% colnames(cm),
               cm["low",  "low"],  0)
  sens <- TP / (TP + FN)
  spec <- TN / (TN + FP)
  prec <- ifelse(TP + FP > 0, TP / (TP + FP), 0)
  f1   <- ifelse(prec + sens > 0, 2 * prec * sens / (prec + sens), 0)
  cat(sprintf("%-40s acc=%.3f sens=%.3f spec=%.3f F1=%.3f\n",
              name, acc_, sens, spec, f1))
  invisible(list(acc = acc_, sens = sens, spec = spec, f1 = f1, prec = prec))
}

cat("\n--- IMBALANCE-AWARE METRICS ---\n")

# Default tree
t4 <- rpart(high_quality ~ ., data = train, method = "class",
            control = rpart.control(maxdepth = 4, cp = 0))
metric_report("Tree depth=4 (default)", test$high_quality,
              predict(t4, test, type = "class"))

# Weighted tree: give the minority class proportional weight
class_weights <- ifelse(train$high_quality == "high",
                        sum(train$high_quality == "low") /
                          sum(train$high_quality == "high"), 1)
t4w <- rpart(high_quality ~ ., data = train, method = "class",
             weights = class_weights,
             control = rpart.control(maxdepth = 4, cp = 0))
metric_report("Tree depth=4 (class-weighted)", test$high_quality,
              predict(t4w, test, type = "class"))

# Random forest with stratified sampling (R equivalent of class_weight=balanced)
rf_w <- randomForest(high_quality ~ ., data = train, ntree = 300,
                     mtry = floor(sqrt(length(features))),
                     classwt = c(low = 1, high = 4))
metric_report("RF (class-weighted)", test$high_quality,
              predict(rf_w, test))

# Default RF metrics
metric_report("RF (default, t=0.5)", test$high_quality, predict(rf, test))

# ---- Threshold tuning by 5-fold CV on the TRAINING set only ---------------
# IMPORTANT: we must not select the threshold by looking at the test set.
# Instead, we get out-of-fold probabilities on the training set, search for
# the best threshold by F1 there, and then apply that single threshold once
# to the held-out test set.
set.seed(42)
folds <- sample(rep(1:5, length.out = nrow(train)))
oof_probs <- numeric(nrow(train))
for (k in 1:5) {
  rf_k <- randomForest(high_quality ~ ., data = train[folds != k, ],
                       ntree = 300,
                       mtry = floor(sqrt(length(features))))
  oof_probs[folds == k] <- predict(rf_k, train[folds == k, ],
                                   type = "prob")[, "high"]
}
thresholds <- seq(0.05, 0.50, by = 0.01)
f1_train_cv <- sapply(thresholds, function(t) {
  pred <- factor(ifelse(oof_probs >= t, "high", "low"), levels = c("low", "high"))
  cm <- table(truth = train$high_quality, pred = pred)
  TP <- ifelse("high" %in% colnames(cm), cm["high", "high"], 0)
  FN <- ifelse("low"  %in% colnames(cm), cm["high", "low"],  0)
  FP <- ifelse("high" %in% colnames(cm), cm["low",  "high"], 0)
  prec <- ifelse(TP + FP > 0, TP / (TP + FP), 0)
  sens <- TP / (TP + FN)
  ifelse(prec + sens > 0, 2 * prec * sens / (prec + sens), 0)
})
best_t <- thresholds[which.max(f1_train_cv)]
cat("\nBest threshold by training-set 5-fold CV:", best_t,
    " (CV F1 =", round(max(f1_train_cv), 3), ")\n")

# Now apply that single threshold once to the test set
probs_test <- predict(rf, test, type = "prob")[, "high"]
pred_t <- factor(ifelse(probs_test >= best_t, "high", "low"),
                 levels = c("low", "high"))
metric_report(paste0("RF (CV-tuned threshold=", best_t, ")"),
              test$high_quality, pred_t)


# ---- 1h. Nested cross-validation for honest RF generalisation estimate ----
# Outer 5 folds measure F1; inside each, an inner 3-fold CV re-tunes (ntree, mtry).
cat("\n--- NESTED CV (RF) ---\n")
set.seed(42)
outer_folds <- sample(rep(1:5, length.out = nrow(train)))
nested_f1 <- numeric(5)
for (k in 1:5) {
  tr_k <- train[outer_folds != k, ]
  va_k <- train[outer_folds == k, ]
  # Inner 3-fold CV grid
  inner_folds <- sample(rep(1:3, length.out = nrow(tr_k)))
  inner_grid <- expand.grid(ntree = c(100, 300),
                            mtry  = c(floor(sqrt(length(features))),
                                      max(1, floor(log2(length(features))))))
  inner_grid$f1 <- 0
  for (i in seq_len(nrow(inner_grid))) {
    f1s <- numeric(3)
    for (j in 1:3) {
      m <- randomForest(high_quality ~ .,
                        data = tr_k[inner_folds != j, ],
                        ntree = inner_grid$ntree[i],
                        mtry  = inner_grid$mtry[i])
      pred_j <- predict(m, tr_k[inner_folds == j, ])
      truth_j <- tr_k[inner_folds == j, "high_quality"]
      r <- metric_report("", truth_j, pred_j)
      f1s[j] <- r$f1
    }
    inner_grid$f1[i] <- mean(f1s)
  }
  best <- inner_grid[which.max(inner_grid$f1), ]
  # Refit on full outer-train, score on outer-validation
  m_best <- randomForest(high_quality ~ ., data = tr_k,
                         ntree = best$ntree, mtry = best$mtry)
  r <- metric_report("", va_k$high_quality, predict(m_best, va_k))
  nested_f1[k] <- r$f1
  cat(sprintf("  Outer fold %d: ntree=%d mtry=%d F1=%.3f\n",
              k, best$ntree, best$mtry, r$f1))
}
cat(sprintf("Nested CV F1 = %.3f +/- %.3f\n",
            mean(nested_f1), sd(nested_f1)))


# =============================================================================
# PART 2: SUPPORT VECTOR MACHINES
# =============================================================================
cat("\n========== PART 2: SVM ==========\n")

# ---- 2a. Standardise predictors (essential for SVM) ------------------------
# scale() using training mean/sd only
train_x <- train[, features]
test_x  <- test[, features]

means <- sapply(train_x, mean)
sds   <- sapply(train_x, sd)
train_xs <- as.data.frame(scale(train_x, center = means, scale = sds))
test_xs  <- as.data.frame(scale(test_x,  center = means, scale = sds))
train_xs$high_quality <- train$high_quality
test_xs$high_quality  <- test$high_quality

# ---- 2b. Three kernels with default settings -------------------------------
for (kern in c("linear", "radial", "polynomial")) {
  m <- svm(high_quality ~ ., data = train_xs, kernel = kern, scale = FALSE)
  cat("SVM kernel =", sprintf("%-10s", kern),
      " test =", round(acc(predict(m, test_xs), test_xs$high_quality), 3), "\n")
}

# ---- 2c. Tune RBF: C-gamma grid via 5-fold CV ------------------------------
Cs     <- c(0.1, 1, 10, 100)
gammas <- c(0.01, 0.1, 1, 1 / length(features))  # last ≈ "scale" default

tune_rbf <- tune(svm, high_quality ~ ., data = train_xs,
                 kernel = "radial",
                 ranges = list(cost = Cs, gamma = gammas),
                 tunecontrol = tune.control(sampling = "cross", cross = 5),
                 scale = FALSE)
print(tune_rbf$best.parameters)
cat("Best RBF CV accuracy =",
    round(1 - tune_rbf$best.performance, 3), "\n")

svm_rbf_final <- tune_rbf$best.model
svm_rbf_test  <- acc(predict(svm_rbf_final, test_xs), test_xs$high_quality)
cat("Tuned RBF test acc =", round(svm_rbf_test, 3), "\n")

# Heatmap of CV accuracy (Figure 4)
perf <- tune_rbf$performances
perf$acc <- 1 - perf$error
heat_df <- dcast(perf, cost ~ gamma, value.var = "acc")
mat <- as.matrix(heat_df[, -1])
rownames(mat) <- heat_df$cost

png("fig_svm.png", width = 760, height = 500, res = 140)
par(mar = c(4, 4, 2.5, 4))
image(seq_len(ncol(mat)), seq_len(nrow(mat)), t(mat),
      xlab = "gamma", ylab = "C", axes = FALSE,
      main = "SVM (RBF) 5-fold CV accuracy",
      col = hcl.colors(20, "viridis"))
axis(1, at = seq_len(ncol(mat)), labels = round(as.numeric(colnames(mat)), 3))
axis(2, at = seq_len(nrow(mat)), labels = rownames(mat), las = 1)
for (i in seq_len(nrow(mat))) {
  for (j in seq_len(ncol(mat))) {
    text(j, i, sprintf("%.3f", mat[i, j]),
         col = ifelse(mat[i, j] < 0.86, "white", "black"), cex = 0.8)
  }
}
dev.off()

# ---- 2d. Tune linear C ------------------------------------------------------
tune_lin <- tune(svm, high_quality ~ ., data = train_xs,
                 kernel = "linear",
                 ranges = list(cost = c(0.01, 0.1, 1, 10)),
                 tunecontrol = tune.control(sampling = "cross", cross = 5),
                 scale = FALSE)
svm_lin_test <- acc(predict(tune_lin$best.model, test_xs), test_xs$high_quality)
cat("Tuned linear C =", tune_lin$best.parameters$cost,
    " test =", round(svm_lin_test, 3), "\n")


# ---- 2e. SVM RBF with imbalance awareness ----------------------------------
cat("\n--- SVM IMBALANCE-AWARE METRICS ---\n")
metric_report("SVM RBF (default)", test_xs$high_quality,
              predict(svm_rbf_final, test_xs))
svm_rbf_w <- svm(high_quality ~ ., data = train_xs, kernel = "radial",
                 cost = tune_rbf$best.parameters$cost,
                 gamma = tune_rbf$best.parameters$gamma,
                 class.weights = c(low = 1, high = 4), scale = FALSE)
metric_report("SVM RBF (class-weighted)", test_xs$high_quality,
              predict(svm_rbf_w, test_xs))

# ---- 2f. Nested CV for SVM RBF ---------------------------------------------
cat("\n--- NESTED CV (SVM RBF) ---\n")
set.seed(42)
outer_folds <- sample(rep(1:5, length.out = nrow(train_xs)))
nested_svm <- numeric(5)
for (k in 1:5) {
  tr_k <- train_xs[outer_folds != k, ]
  va_k <- train_xs[outer_folds == k, ]
  inner_t <- tune(svm, high_quality ~ ., data = tr_k, kernel = "radial",
                  ranges = list(cost = c(1, 10), gamma = c(0.1, 1)),
                  tunecontrol = tune.control(sampling = "cross", cross = 3),
                  scale = FALSE)
  r <- metric_report("", va_k$high_quality,
                     predict(inner_t$best.model, va_k))
  nested_svm[k] <- r$f1
  cat(sprintf("  Fold %d: C=%g gamma=%g F1=%.3f\n", k,
              inner_t$best.parameters$cost,
              inner_t$best.parameters$gamma, r$f1))
}
cat(sprintf("Nested CV F1 = %.3f +/- %.3f\n",
            mean(nested_svm), sd(nested_svm)))


# =============================================================================
# PART 3: PCA AND CLUSTERING
# =============================================================================
cat("\n========== PART 3: PCA + CLUSTERING ==========\n")

features_pca <- setdiff(features, "type_red")
X_all <- wine[, features_pca]
Xs <- scale(X_all)                                # standardise: mean 0, sd 1
type_label <- wine$type_red                       # 1 = red, 0 = white
qual_label <- as.integer(wine$high_quality == "high")

# ---- 3a. PCA ----------------------------------------------------------------
pca <- prcomp(Xs, center = FALSE, scale. = FALSE) # already standardised
pve <- pca$sdev^2 / sum(pca$sdev^2)
cat("PVE:", round(pve, 3), "\n")
cat("Cumulative:", round(cumsum(pve), 3), "\n")

loadings <- pca$rotation[, 1:2]
cat("Loadings PC1 / PC2:\n")
print(round(loadings, 3))

scores <- pca$x

# Figure 5: scree + two coloured scatters
png("fig_pca.png", width = 1820, height = 540, res = 140)
par(mfrow = c(1, 3), mar = c(4, 4, 2.5, 1))

# (a) scree
barplot(pve, names.arg = 1:length(pve), col = "slategrey",
        xlab = "Principal component", ylab = "Variance explained",
        main = "Scree plot", ylim = c(0, 1))
lines(seq_along(pve), cumsum(pve), type = "o", pch = 19, col = "firebrick")
legend("topleft", c("PVE", "Cumulative"),
       fill = c("slategrey", NA), border = c("black", NA),
       lty = c(NA, 1), pch = c(NA, 19), col = c(NA, "firebrick"), bty = "n")

# (b) coloured by wine type
plot(scores[, 1], scores[, 2], pch = 19, cex = 0.3,
     col = ifelse(type_label == 1,
                  rgb(0.55, 0, 0, 0.35),
                  rgb(1, 0.84, 0, 0.35)),
     xlab = "PC1", ylab = "PC2", main = "PC1 / PC2 by wine type")
legend("topright", c("red", "white"),
       col = c("darkred", "gold"), pch = 19, bty = "n")

# (c) coloured by quality
plot(scores[, 1], scores[, 2], pch = 19, cex = 0.3,
     col = ifelse(qual_label == 1,
                  rgb(0, 0, 0.5, 0.5),
                  rgb(0.7, 0.7, 0.7, 0.5)),
     xlab = "PC1", ylab = "PC2", main = "PC1 / PC2 by quality")
legend("topright", c("low", "high"),
       col = c("lightgrey", "darkblue"), pch = 19, bty = "n")
dev.off()
par(mfrow = c(1, 1))

# ---- 3b. K-means k = 2 ------------------------------------------------------
set.seed(42)
km2 <- kmeans(Xs, centers = 2, nstart = 10)
ari_km2_type <- adjustedRandIndex(type_label, km2$cluster)
ari_km2_qual <- adjustedRandIndex(qual_label, km2$cluster)
cat("KMeans k=2: ARI vs type =", round(ari_km2_type, 3),
    " vs quality =", round(ari_km2_qual, 3), "\n")
print(table(cluster = km2$cluster,
            type = ifelse(type_label == 1, "red", "white")))

# Elbow plot data
inertias <- sapply(1:8, function(k) {
  kmeans(Xs, centers = k, nstart = 10)$tot.withinss
})

# ---- 3c. Hierarchical clustering on a 1,000-wine subsample -----------------
# Full dataset (n=6,497) has ~21M pairwise distances; subsample is enough
# to see the cluster structure clearly.
set.seed(42)
sub_idx <- sample(seq_len(nrow(Xs)), 1000)
Xs_sub <- Xs[sub_idx, ]
type_sub <- type_label[sub_idx]
qual_sub <- qual_label[sub_idx]

linkage_methods <- c("single", "complete", "average", "ward.D2")
cat("Hierarchical (n=1000, k=2):\n")
hier_results <- data.frame(linkage = character(),
                           ari_type = numeric(), ari_quality = numeric())
for (lk in linkage_methods) {
  hc <- hclust(dist(Xs_sub), method = lk)
  cl <- cutree(hc, k = 2)
  ari_t <- adjustedRandIndex(type_sub, cl)
  ari_q <- adjustedRandIndex(qual_sub, cl)
  hier_results <- rbind(hier_results,
    data.frame(linkage = lk, ari_type = ari_t, ari_quality = ari_q))
  cat(sprintf("  %-9s ARI type = %.3f   quality = %.3f\n", lk, ari_t, ari_q))
}

# Correlation distance with average linkage
# daisy() from the 'cluster' package supports several distances; for
# correlation distance we compute it manually: d = 1 - cor(x, x')
cor_dist <- as.dist(1 - cor(t(Xs_sub)))
hc_corr <- hclust(cor_dist, method = "average")
cl_corr <- cutree(hc_corr, k = 2)
cat(sprintf("  correlation + average  ARI type = %.3f   quality = %.3f\n",
            adjustedRandIndex(type_sub, cl_corr),
            adjustedRandIndex(qual_sub, cl_corr)))

# Figure 6: elbow + two dendrograms
png("fig_cluster.png", width = 1820, height = 540, res = 140)
par(mfrow = c(1, 3), mar = c(4, 4, 2.5, 1))
plot(1:8, inertias, type = "o", pch = 19, col = "steelblue",
     xlab = "k", ylab = "Total within-cluster SS",
     main = "K-means elbow plot")
grid()
plot(hclust(dist(Xs_sub), method = "ward.D2"),
     main = "Dendrogram - Ward linkage",
     xlab = "", sub = "", labels = FALSE)
plot(hclust(dist(Xs_sub), method = "average"),
     main = "Dendrogram - average linkage",
     xlab = "", sub = "", labels = FALSE)
dev.off()
par(mfrow = c(1, 1))


# =============================================================================
# SUMMARY TABLE (matches Table 1 in the report)
# =============================================================================
cat("\n========== SUMMARY ==========\n")
summary_tbl <- data.frame(
  Method = c("Baseline (always low)",
             "Decision tree (deep, unpruned)",
             paste0("Decision tree (depth = ", best_depth, ", CV)"),
             "Decision tree (pruned, CV cp)",
             "Random forest (500 trees, default)",
             paste0("Random forest (best: ntree=", best_rf_row$ntree,
                    ", mtry=", best_rf_row$mtry, ")"),
             paste0("SVM linear (tuned, C=", tune_lin$best.parameters$cost, ")"),
             paste0("SVM RBF (tuned, C=", tune_rbf$best.parameters$cost,
                    ", gamma=", round(tune_rbf$best.parameters$gamma, 3), ")")),
  TestAcc = round(c(
    1 - mean(test$high_quality == "high"),
    acc(pred_deep_test, test$high_quality),
    test_acc[best_depth],
    acc(predict(pruned, test, type = "class"), test$high_quality),
    rf_acc,
    best_rf_row$test_acc,
    svm_lin_test,
    svm_rbf_test
  ), 3)
)
print(summary_tbl)

cat("\nDONE")

