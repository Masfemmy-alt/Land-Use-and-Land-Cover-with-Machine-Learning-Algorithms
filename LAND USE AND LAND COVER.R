#====================================================
# R for GIS and Remote Sensing Mentorship Program
# Authored by Ayoola John Oluwafemi
# 
#====================================================

#----------------------------------------------------
# SECTION ZERO: INSTALL NECESSARY PACKAGES
#
# Go through this section if you haven't installed 
# these packages.
# Remove the comments
#----------------------------------------------------

# install.packages("terra")
# install.packages(“sf”)
# install.packages(“tmap”)

#----------------------------------------------------
# SECTION ONE: SETTING UP THE ENVIRONMENT
#----------------------------------------------------

# 1. Set working directory ----
setwd("C:/Users/Ayoola_John/OneDrive/Desktop/R4GIS/Week4") # Change the file path to your working directory
getwd() # check the file path of the current directory

# 2. Load packages ----
library(sf)
library(terra)
library(tmap)
library(caret)
library(ggplot2)
library(dplyr)
library(RColorBrewer)
library(randomForest)
library(e1071)
library(raster)
library(rpart)



#----------------------------------------------------
# SECTION TWO: RASTER DATA EXPLORATION
#----------------------------------------------------

# 3. Import/read data -----
bt <- st_read("C:/Users/Ayoola_John/OneDrive/Desktop/R4GIS/Week3/data/blantyre_city.shp") # study area


b1 <- rast("landsat/LC08_L1TP_167071_20251024_20251121_02_T1_B1.TIF")
b2 <- rast("landsat/LC08_L1TP_167071_20251024_20251121_02_T1_B2.TIF")
b3 <- rast("landsat/LC08_L1TP_167071_20251024_20251121_02_T1_B3.TIF")
b4 <- rast("landsat/LC08_L1TP_167071_20251024_20251121_02_T1_B4.TIF")
b5 <- rast("landsat/LC08_L1TP_167071_20251024_20251121_02_T1_B5.TIF")
b6 <- rast("landsat/LC08_L1TP_167071_20251024_20251121_02_T1_B6.TIF")
b7 <- rast("landsat/LC08_L1TP_167071_20251024_20251121_02_T1_B7.TIF")


#----------------------------------------------------
# SECTION THREE: CREATE COMPOSITE RASTER 
#----------------------------------------------------
# Create a Composite image : Stack of 6 bands
# b2, b3, b4, b5, b6 and b7.

l8 <- c(b2, b3, b4, b5, b6, b7)
names(l8) <- c('b2', 'b3', 'b4', 'b5', 'b6', 'b7')

#Plot from composite image
plotRGB(l8, r='b4', g='b3', b='b2', stretch="lin", axes=TRUE)

#----------------------------------------------------
# SECTION FOUR: EXTRACT STUDY AREA IMAGE
#----------------------------------------------------

# Crop the image to blantyre city boundary
# so as not to plot no data values(black portions)

bt <- st_transform(bt, crs = 4326)
l8 <- project(l8, "EPSG:4326", method = "bilinear")

btl8 <- crop(l8, bt)

plotRGB(btl8, r='b4', g='b3', b='b2', stretch="lin", axes=TRUE)

# mask unwanted areas in the image using blantyre city boundary

btl8_mask <- mask(btl8, bt)

plotRGB(btl8_mask, r='b4', g='b3', b='b2', stretch="hist", axes=TRUE)

plotRGB(btl8_mask, r='b5', g='b4', b='b3', stretch="hist", axes=TRUE)

#Export the masked output
writeRaster(btl8_mask, "btl8_composite.TIF", overwrite=TRUE)


#----------------------------------------------------
# SECTION FIVE: SUPERVISED IMAGE CLASSIFICATION
#----------------------------------------------------

# Import training data
# LCID
# 1: Vegetation
# 2: Built-up
# 3: Bareland
# 4: Agriculture
# 5: Water body

training <- st_read("training.shp")

plot(training$geometry)

tm_shape(bt) + 
  tm_borders() +
  tm_shape(training) + 
  tm_symbols( fill = "LCID", size = 0.6)

plotRGB(btl8_mask, r='b5', g='b4', b='b3', stretch="hist", axes=TRUE)
plot(training$geometry, add=TRUE)



# Extract training reflectance values for sample locations
df <- terra::extract(btl8_mask, training, ID = FALSE)
# Check the extracted values
head(df)

# combine lulc class information with extracted values
sampdata <- data.frame(class = training$LCID, df)
names(training)

par(mfrow = c(2,2))


# Train the model
cartmodel <- rpart(as.factor(class)~., data = sampdata, method = 'class', minsplit = 5)

print(cartmodel)

# Plot the trained classification tree
plot(cartmodel, uniform=TRUE, main="Classification Tree")
text(cartmodel, cex = 1)

classified <- predict(btl8_mask, cartmodel, na.rm = TRUE)
classified

plot(classified)

# Make a SpatRaster that shows, for each grid cell, the LULC class with the 
# highest probability
btlc <- which.max(classified)
btlc

# Final map
cls <- c("Vegetation","Water","Built-up","Bareland","Farmland")
df <- data.frame(id = 1:5, class=cls)

levels(btlc) <- df
btlc

mycolor <- c("green", "blue","red", "yellow", "cyan")


plot(btlc, col=mycolor, main= "Blantyre City, LULC (CART)")

# Train the Random Forest model
rfmodel <- randomForest(class ~ ., data = sampdata, ntree = 500, mtry = 3, importance = TRUE)
print(rfmodel)

sampdata$class

# Predict on the raster stack
# btl8_mask should be a raster stack with the same layers as used in sampdata
rfclassified <- predict(btl8_mask, rfmodel, type = "response")

# Assign meaningful class names
# Make sure these match the levels in your training data
class_names <- c("Vegetation", "Water", "Built-up", "Bareland", "Farmland")
levels(rfclassified) <- data.frame(ID = 1:5, class = class_names)

# Plot the classified map
mycolor <- c("green", "blue", "red", "yellow", "cyan")
plot(rfclassified, col = mycolor, legend = TRUE, main = "Blantyre City, LULC (RF)")

# -------------------------
# 1. Prepare training data
# -------------------------
sampdata$class <- as.factor(sampdata$class)  # Ensure class is a factor

# -------------------------
# 2. Train SVM model
# -------------------------
svm_model <- svm(class ~ ., 
                 data = sampdata, 
                 kernel = "radial", 
                 cost = 1, 
                 gamma = 0.1,
                 probability = TRUE)

print(svm_model)

# -------------------------
# 3. Predict on raster stack
# -------------------------
# btl8_mask: raster stack of predictors with same names as sampdata columns
svm_pred <- raster::predict(btl8_mask, model = svm_model, na.rm=TRUE)

# -------------------------
# 4. Define LULC classes and colors
# -------------------------
class_names <- c("Vegetation", "Water", "Built-up", "Bareland", "Farmland")
class_colors <- c("green", "blue", "red", "yellow", "cyan")

# Create a Raster Attribute Table (RAT) for proper legend
rat <- data.frame(ID = 1:5, class = class_names)
levels(svm_pred) <- rat

# -------------------------
# 5. Plot classified map
# -------------------------
plot(svm_pred, 
     col = class_colors, 
     legend = TRUE, 
     main = "Blantyre City,LULC (SVM)")

par(mfrow = c(1,1))


#====================================================
# Model Evaluation and Visualization
#====================================================

# Ensure class is factor
sampdata$class <- as.factor(sampdata$class)

#----------------------------------------
# 1. Split data into training/testing sets
#----------------------------------------
set.seed(123)
trainIndex <- createDataPartition(sampdata$class, p = 0.7, list = FALSE)
trainData <- sampdata[trainIndex, ]
testData  <- sampdata[-trainIndex, ]

#----------------------------------------
# 2. Train models on training set
#----------------------------------------

# CART
cart_model <- rpart(class ~ ., data = trainData, method = 'class', minsplit = 5)
cart_pred <- predict(cart_model, testData, type = "class")

plot(cart_pred)

# Random Forest
rf_model <- randomForest(class ~ ., data = trainData, ntree = 500, mtry = 3, importance = TRUE)
rf_pred <- predict(rf_model, testData, type = "response")

plot(rf_pred)
# SVM
svm_model <- svm(class ~ ., data = trainData, kernel = "radial", cost = 1, gamma = 0.1)
svm_pred <- predict(svm_model, testData)

#----------------------------------------
# 3. Compute Confusion Matrices
#----------------------------------------
cart_cm <- confusionMatrix(cart_pred, testData$class)
rf_cm   <- confusionMatrix(rf_pred, testData$class)
svm_cm  <- confusionMatrix(svm_pred, testData$class)

# Print accuracy
cat("CART Accuracy:", cart_cm$overall['Accuracy'], "\n")
cat("RF Accuracy:", rf_cm$overall['Accuracy'], "\n")
cat("SVM Accuracy:", svm_cm$overall['Accuracy'], "\n")

# ---------------- CART Metrics ----------------
cart_kappa     <- cart_cm$overall["Kappa"]
cart_precision <- cart_cm$byClass[,"Precision"]
cart_recall    <- cart_cm$byClass[,"Recall"]
cart_f1        <- cart_cm$byClass[,"F1"]

#5. Print neatly
#====================================================
cat("\n===== CART Metrics =====\n")
print(cart_kappa)
print(cart_precision)
print(cart_recall)
print(cart_f1)

#====================================================
# Arrange Metrics into One Table
#====================================================

model_metrics <- data.frame(
  Model      = c("CART", "Random Forest", "SVM"),
  Accuracy   = c(cart_cm$overall["Accuracy"],
                 rf_cm$overall["Accuracy"],
                 svm_cm$overall["Accuracy"]),
  Kappa      = c(cart_cm$overall["Kappa"],
                 rf_cm$overall["Kappa"],
                 svm_cm$overall["Kappa"]),
  Precision  = c(mean(cart_cm$byClass[,"Precision"], na.rm=TRUE),
                 mean(rf_cm$byClass[,"Precision"],   na.rm=TRUE),
                 mean(svm_cm$byClass[,"Precision"],  na.rm=TRUE)),
  Recall     = c(mean(cart_cm$byClass[,"Recall"], na.rm=TRUE),
                 mean(rf_cm$byClass[,"Recall"],   na.rm=TRUE),
                 mean(svm_cm$byClass[,"Recall"],  na.rm=TRUE)),
  F1_Score   = c(mean(cart_cm$byClass[,"F1"], na.rm=TRUE),
                 mean(rf_cm$byClass[,"F1"],   na.rm=TRUE),
                 mean(svm_cm$byClass[,"F1"],  na.rm=TRUE))
)

print(model_metrics)

library(tidyverse)

# Convert wide table to long format
metrics_long <- model_metrics %>%
  pivot_longer(cols = -Model, names_to = "Metric", values_to = "Value")

#====================================================
# Professional Bar Plot with Wide Bins and Spacing
#====================================================

ggplot(metrics_long, aes(x = Metric, y = Value, fill = Model)) +
  geom_bar(stat = "identity",
           position = position_dodge(width = 0.7),  # spacing between bars of different models
           width = 0.8,                             # wide bars
           color = "black") +
  scale_fill_brewer(palette = "Dark2") +
  scale_x_discrete(expand = expansion(add = c(1, 1.5))) +  # wide space around metrics
  labs(
    title = "Model Performance Comparison",
    x = "Metrics",
    y = "Metric Value",
    fill = "Model"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(face = "bold", size = 18, hjust = 0.5),
    axis.text.x = element_text(angle = 45, hjust = 1, face = "bold"),
    legend.position = "right",
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),      # optional: remove vertical grid lines
    strip.text = element_text(face = "bold")
  )

#====================================================
# Line Plot Comparing Metrics Across Models
#====================================================

ggplot(metrics_long, aes(x = Model, y = Value, group = Metric, color = Metric)) +
  geom_line(size = 1.3) +
  geom_point(size = 3) +
  scale_color_brewer(palette = "Dark2") +
  labs(
    title = "Model Performance Metrics Comparison",
    x = "Model",
    y = "Metric Value",
    color = "Metric"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(face = "bold", size = 18),
    axis.text.x = element_text(angle = 20, hjust = 1),
    legend.title = element_text(face = "bold"),
    panel.grid.minor = element_blank()
  )

varImpPlot(rf_model, main = "Random Forest Feature Importance")
