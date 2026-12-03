# Leaf Disease Classification - Model Comparison

## Dataset
- Training images: 39,348
- Test images: 10,709
- Number of classes: 38

## Results

|Model|Accuracy|Macro Precision|Macro Recall|Macro F1-score|Training Time (minutes)|Inference Time (ms/image)|
|---|---|---|---|---|---|---|
|Custom CNN|0.8434027453543749|0.8355058054138604|0.8532234500861016|0.8270463615818598|811.7191353283334|11.289686506676825|
|MobileNetV2|0.9613409281912411|0.9480950930196093|0.9549462673792881|0.950842001186051|37.34900100333349|17.17742497899054|

## Conclusion

MobileNetV2 achieved the highest macro F1-score.

MobileNetV2 used ImageNet pretrained features with a frozen
feature extractor and a trained classification head.

The custom CNN was trained from scratch.

The inference measurements were collected on the same CPU-only
machine. Actual timing can vary with system load.

The MobileNetV2 training pipeline time includes feature extraction
for training, validation and test datasets, plus classifier training.
The CNN training time measures its model.fit training stage.
