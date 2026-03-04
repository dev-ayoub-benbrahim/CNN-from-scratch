# The Key Difference: LOCAL vs GLOBAL connections

Each neuron only looks at a SMALL LOCAL PATCH of the image

Input (28×28 image) → Conv layer uses 3×3 filter
                    → Each filter only connects to 9 pixels at a time!

Benefit:
- FEWER connections (more efficient)
- Preserves spatial relationships
- Understands "neighboring pixels matter together"

At each position, you compute: sum of (image patch × filter)
This creates a feature map - showing "where in the image does this pattern appear?"

# POOLING (dimension reduction)
Before pooling (4×4):
1 3 2 4
5 6 7 8
2 1 4 3
9 2 7 5

Max Pooling (2×2 windows):
Look at each 2×2 region, take the MAX:

Top-left 2×2: max(1,3,5,6) = 6
Top-right 2×2: max(2,4,7,8) = 8
Bottom-left 2×2: max(2,1,9,2) = 9
Bottom-right 2×2: max(4,3,7,5) = 7

After pooling (2×2):
6 8
9 7
Reduces size (faster computation) while keeping important features!

# The edge problem: At corners and edges, the filter "hangs off" the image
Solutions:

Padding: Add extra border of zeros around image
Valid convolution: Only slide filter where it fully fits (image shrinks)

sliding 1 pixel at a time - this is called stride = 1