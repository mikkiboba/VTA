# M19-Q: 28x28x256 -> 512, tile=28, chunks=1
# Signed INT8, symmetric weights, affine activations, scale=2^(-shift)
dw_begin:
0, 0, 0
0, 16, 1
0, 32, 2
0, 480, 3
0, 496, 4
0, 512, 5
0, 960, 6
0, 976, 7
0, 992, 8
1, 1, 9
1, 17, 10
1, 33, 11
1, 481, 12
1, 497, 13
1, 513, 14
1, 961, 15
1, 977, 16
1, 993, 17
2, 2, 18
2, 18, 19
2, 34, 20
2, 482, 21
2, 498, 22
2, 514, 23
2, 962, 24
2, 978, 25
2, 994, 26
3, 3, 27
3, 19, 28
3, 35, 29
3, 483, 30
3, 499, 31
3, 515, 32
3, 963, 33
3, 979, 34
3, 995, 35
4, 4, 36
4, 20, 37
4, 36, 38
4, 484, 39
4, 500, 40
4, 516, 41
4, 964, 42
4, 980, 43
4, 996, 44
5, 5, 45
5, 21, 46
5, 37, 47
5, 485, 48
5, 501, 49
5, 517, 50
5, 965, 51
5, 981, 52
5, 997, 53
6, 6, 54
6, 22, 55
6, 38, 56
6, 486, 57
6, 502, 58
6, 518, 59
6, 966, 60
6, 982, 61
6, 998, 62
7, 7, 63
7, 23, 64
7, 39, 65
7, 487, 66
7, 503, 67
7, 519, 68
7, 967, 69
7, 983, 70
7, 999, 71
8, 8, 72
8, 24, 73
8, 40, 74
8, 488, 75
8, 504, 76
8, 520, 77
8, 968, 78
8, 984, 79
8, 1000, 80
9, 9, 81
9, 25, 82
9, 41, 83
9, 489, 84
9, 505, 85
9, 521, 86
9, 969, 87
9, 985, 88
9, 1001, 89
10, 10, 90
10, 26, 91
10, 42, 92
10, 490, 93
10, 506, 94
10, 522, 95
10, 970, 96
10, 986, 97
10, 1002, 98
11, 11, 99
11, 27, 100
11, 43, 101
11, 491, 102
11, 507, 103
11, 523, 104
11, 971, 105
11, 987, 106
11, 1003, 107
12, 12, 108
12, 28, 109
12, 44, 110
12, 492, 111
12, 508, 112
12, 524, 113
12, 972, 114
12, 988, 115
12, 1004, 116
13, 13, 117
13, 29, 118
13, 45, 119
13, 493, 120
13, 509, 121
13, 525, 122
13, 973, 123
13, 989, 124
13, 1005, 125
14, 14, 126
14, 30, 127
14, 46, 128
14, 494, 129
14, 510, 130
14, 526, 131
14, 974, 132
14, 990, 133
14, 1006, 134
15, 15, 135
15, 31, 136
15, 47, 137
15, 495, 138
15, 511, 139
15, 527, 140
15, 975, 141
15, 991, 142
15, 1007, 143
dw_end:

pw0_begin:
448, 0, 9
448, 1, 10
448, 2, 11
448, 3, 12
448, 4, 13
448, 5, 14
448, 6, 15
448, 7, 16
448, 8, 17
448, 9, 18
448, 10, 19
448, 11, 20
448, 12, 21
448, 13, 22
448, 14, 23
448, 15, 24
pw0_end:

qdw_begin:
0, 0, 0
qdw_end:

qpw_begin:
448, 0, 0
qpw_end:

barrier_begin:
barrier_end:

LOAD(UOP[0], MEM[@UOP_ADDR@, 162])
LOAD(WGT[0], MEM[@DW_ADDR@, 1, 9, 9])

# Output row 0, columns 0..27
LOAD(INP[0], MEM[@INP_ADDR@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 1, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+480@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+896@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 2, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+960@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+1792@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 3, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+1440@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+2688@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 4, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+1920@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+3584@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 5, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+2400@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+4480@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 6, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+2880@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+5376@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 7, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+3360@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+6272@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 8, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+3840@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+7168@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 9, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+4320@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+8064@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 10, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+4800@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+8960@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 11, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+5280@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+9856@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 12, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+5760@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+10752@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 13, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+6240@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+11648@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 14, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+6720@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+12544@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 15, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+7200@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+13440@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 16, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+7680@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+14336@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 17, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+8160@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+15232@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 18, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+8640@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+16128@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 19, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+9120@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+17024@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 20, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+9600@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+17920@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 21, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+10080@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+18816@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 22, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+10560@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+19712@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 23, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+11040@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+20608@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 24, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+11520@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+21504@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 25, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+12000@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+22400@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 26, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+12480@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST, EX->LD)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+23296@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

# Output row 27, columns 0..27
POP(EX->LD)
LOAD(INP[0], MEM[@INP_ADDR+12960@, 3, 480, 480])
PUSH(LD->EX)

POP(LD->EX, ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
LOAD(ACC[0], MEM[@BDW_ADDR@, 1, 448, 448])
LOAD(ACC[448], MEM[@BPW_ADDR@, 1, 896, 896])

FOR (28, 1) UOP (dw_begin, dw_end) FACTORS(16, 0, 16, 0, 0, 0)
GEMM.DIAG(ACC[0:144], INP[0:144], WGT[0:144])
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[160:161], 3)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[160:161], -5)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[160:161], -128)
FOR (448, 1) UOP (qdw_begin, qdw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[160:161], 127)
ACC_TO_INP(INP[0], ACC[0], 448)
PUSH(EX->LD)

POP(EX->LD)
LOAD(WGT[9], MEM[@PW_ADDR@, 1, 512, 512])
PUSH(LD->EX)

POP(LD->EX)
FOR (32, 28) UOP (pw0_begin, pw0_end) FACTORS(1, 32, 0, 16, 16, 0)
GEMM(ACC[144:160], INP[144:160], WGT[144:160])
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.SHR(DST[161:162], 5)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.ADD(DST[161:162], 11)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MAX(DST[161:162], -128)
FOR (896, 1) UOP (qpw_begin, qpw_end) FACTORS(1, 0, 0, 0)
ALU.MIN(DST[161:162], 127)
PUSH(EX->ST)

POP(EX->ST)
STOR(MEM[@OUT_ADDR+24192@, 1, 896, 896], ACC[448])
PUSH(ST->EX)

POP(ST->EX)
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST(ACC[162:162])
FINISH
