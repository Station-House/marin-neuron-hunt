# Family analysis: extract

13 members: affection, amusement, anger, anxiety, awe, disgust, fear, gratitude, joy, pride, sadness, shame, surprise. Background: neutral (in-domain control: neutral). 5218 units. Intensity: none.

Layer **12** of 24 (fixed by --layer). Directions are fit on one half of the documents; numbers are from the other half.

| | layer 12 | layer 0 | bag-of-words |
|---|---|---|---|
| Shared axis: AUROC, held-out member vs neutral | 0.776 | 0.759 | 0.645 |
| Shared axis: in-distribution ceiling vs neutral | 0.799 | | |
| Map: split-half agreement | 0.956 | 0.905 | 0.791 |
| Map: match with R1 [95% CI] | 0.522 [0.47, 0.56] | 0.352 | 0.057 |
| Map: match with R2 [95% CI] | 0.691 [0.66, 0.71] | 0.579 | 0.389 |

Map communities at layer 12: {affection, awe, joy, pride}; {amusement, surprise}; {anger, anxiety, disgust, fear, sadness, shame}; {gratitude}

Edges whose 95% interval is above 0 (strongest first): anxiety–fear 0.62, disgust–fear 0.53, fear–sadness 0.53, anxiety–sadness 0.50, affection–joy 0.48, fear–shame 0.48, anxiety–shame 0.46, sadness–shame 0.46, anger–disgust 0.45, disgust–shame 0.44, affection–pride 0.33, amusement–surprise 0.33

## Every layer (descriptive)

| layer | shared axis vs neutral | map split-half | map vs R1 | map vs R2 |
|---|---|---|---|---|
| 0 | 0.759 | 0.905 | 0.352 | 0.579 |
| 1 | 0.772 | 0.905 | 0.362 | 0.579 |
| 2 | 0.770 | 0.923 | 0.362 | 0.569 |
| 3 | 0.781 | 0.939 | 0.405 | 0.627 |
| 4 | 0.776 | 0.946 | 0.443 | 0.633 |
| 5 | 0.789 | 0.954 | 0.461 | 0.656 |
| 6 | 0.790 | 0.957 | 0.459 | 0.661 |
| 7 | 0.787 | 0.956 | 0.468 | 0.659 |
| 8 | 0.785 | 0.962 | 0.494 | 0.690 |
| 9 | 0.785 | 0.957 | 0.500 | 0.692 |
| 10 | 0.779 | 0.952 | 0.507 | 0.690 |
| 11 | 0.777 | 0.953 | 0.513 | 0.686 |
| 12 | 0.776 | 0.956 | 0.522 | 0.691 |
| 13 | 0.775 | 0.956 | 0.511 | 0.672 |
| 14 | 0.779 | 0.941 | 0.485 | 0.663 |
| 15 | 0.777 | 0.953 | 0.496 | 0.653 |
| 16 | 0.771 | 0.951 | 0.472 | 0.648 |
| 17 | 0.760 | 0.947 | 0.455 | 0.634 |
| 18 | 0.757 | 0.942 | 0.483 | 0.642 |
| 19 | 0.754 | 0.940 | 0.485 | 0.650 |
| 20 | 0.749 | 0.937 | 0.488 | 0.653 |
| 21 | 0.745 | 0.936 | 0.486 | 0.646 |
| 22 | 0.740 | 0.934 | 0.482 | 0.649 |
| 23 | 0.706 | 0.918 | 0.481 | 0.645 |
