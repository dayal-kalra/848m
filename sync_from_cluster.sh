#!/usr/bin/env bash
rsync -avhz --progress dayal@nexuscml00.umiacs.umd.edu:/fs/nexus-scratch/dayal/CMSC848M/project/results/ ./results/
rsync -avhz --progress dayal@nexuscml00.umiacs.umd.edu:/fs/nexus-scratch/dayal/CMSC848M/project/ckpts/ ./ckpts/
rsync -avhz --progress dayal@nexuscml00.umiacs.umd.edu:/fs/nexus-scratch/dayal/CMSC848M/project/out/ ./out/
rsync -avhz --progress dayal@nexuscml00.umiacs.umd.edu:/fs/nexus-scratch/dayal/CMSC848M/project/err/ ./err/
