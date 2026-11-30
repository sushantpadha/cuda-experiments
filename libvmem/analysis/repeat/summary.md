5 rounds; time is the trace length; peaks are above the value at the start

| gemm | ok | time | peak VRAM | peak DRAM | hints moved | already in place | refused |
|---|---|---|---|---|---|---|---|
| raw | 5/5 | 21.5 s [21.5 s, 21.5 s] | 5223 MiB [5223 MiB, 5223 MiB] | 365 MiB [351 MiB, 377 MiB] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| uvm | 5/5 | 21.5 s [21.5 s, 21.5 s] | 5223 MiB [5223 MiB, 5223 MiB] | 385 MiB [352 MiB, 390 MiB] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| vmem-local | 5/5 | 20.7 s [20.7 s, 20.7 s] | 5625 MiB [5433 MiB, 5753 MiB] | 1170 MiB [1024 MiB, 1367 MiB] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| vmem | 5/5 | 20.7 s [20.7 s, 20.8 s] | 5225 MiB [5049 MiB, 5225 MiB] | 1593 MiB [1579 MiB, 1764 MiB] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |

| image | ok | time | peak VRAM | peak DRAM | hints moved | already in place | refused |
|---|---|---|---|---|---|---|---|
| raw | 5/5 | 13.0 s [12.9 s, 13.3 s] | 5767 MiB [5767 MiB, 5767 MiB] | 6301 MiB [6169 MiB, 6551 MiB] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| uvm | 5/5 | 8.8 s [8.7 s, 8.8 s] | 5767 MiB [5767 MiB, 5767 MiB] | 6556 MiB [6537 MiB, 6566 MiB] | 120 [120, 120] | 0 [0, 0] | 0 [0, 0] |
| vmem-local | 5/5 | 4.3 s [4.1 s, 4.5 s] | 1907 MiB [1907 MiB, 2195 MiB] | 6917 MiB [6728 MiB, 6975 MiB] | 120 [120, 120] | 0 [0, 0] | 0 [0, 0] |
| vmem | 5/5 | 3.1 s [3.0 s, 3.2 s] | 5069 MiB [4845 MiB, 5229 MiB] | 3347 MiB [3303 MiB, 3631 MiB] | 69 [68, 71] | 22 [21, 23] | 29 [27, 30] |

| mix | ok | time | peak VRAM | peak DRAM | hints moved | already in place | refused |
|---|---|---|---|---|---|---|---|
| raw | 5/5 | 12.8 s [12.8 s, 12.8 s] | 5767 MiB [5767 MiB, 5767 MiB] | 1691 MiB [1576 MiB, 1705 MiB] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| uvm | 5/5 | 13.0 s [13.0 s, 13.0 s] | 5767 MiB [5767 MiB, 5767 MiB] | 3846 MiB [3806 MiB, 3880 MiB] | 60 [60, 60] | 0 [0, 0] | 0 [0, 0] |
| vmem-local | 5/5 | 8.4 s [8.4 s, 8.4 s] | 4013 MiB [3789 MiB, 4013 MiB] | 3968 MiB [3946 MiB, 3990 MiB] | 60 [60, 60] | 0 [0, 0] | 0 [0, 0] |
| vmem | 5/5 | 8.5 s [8.5 s, 8.5 s] | 4589 MiB [4365 MiB, 4717 MiB] | 3317 MiB [3227 MiB, 3434 MiB] | 53 [53, 53] | 3 [3, 3] | 4 [4, 4] |

