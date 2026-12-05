#!/bin/bash
set -e

export UCX_TLS=self,sm,tcp
export OMPI_MCA_btl=self,vader,tcp
export OMPI_MCA_pml=ob1

QE_BIN="/usr/bin"
NCORES="${NCORES:-1}"

if [ "$NCORES" -gt 1 ]; then
    MPI="mpirun -np $NCORES"
    echo "Using MPI with $NCORES cores"
else
    MPI=""
    echo "Single-core mode (set NCORES=N to parallelize)"
fi

echo "=== Step 1: SCF ==="
$MPI $QE_BIN/pw.x < 01_scf.in > 01_scf.out 2>&1
if grep -q "JOB DONE" 01_scf.out; then echo "  OK"; else echo "  FAILED"; tail -30 01_scf.out; exit 1; fi

echo "=== Step 2: NSCF ==="
$MPI $QE_BIN/pw.x < 02_nscf.in > 02_nscf.out 2>&1
if grep -q "JOB DONE" 02_nscf.out; then echo "  OK"; else echo "  FAILED"; tail -30 02_nscf.out; exit 1; fi

echo "=== Step 3: Phonons (slow: 30-60 min single-core) ==="
$MPI $QE_BIN/ph.x < 03_ph.in > 03_ph.out 2>&1
if grep -q "JOB DONE" 03_ph.out; then echo "  OK"; else echo "  FAILED"; tail -30 03_ph.out; exit 1; fi

echo "=== Step 4: EPW ==="
$MPI $QE_BIN/epw.x < 04_epw.in > 04_epw.out 2>&1
if grep -q "JOB DONE" 04_epw.out; then echo "  OK"; else echo "  FAILED"; tail -50 04_epw.out; exit 1; fi

echo "=== Step 5: Extract lambda_ij ==="
if [ -f nb.lambda_pairs ]; then
    python3 extract_lambda.py nb.lambda_pairs > nb_lambda_ij.txt
    echo ""
    cat nb_lambda_ij.txt
fi

echo ""
echo "Pipeline complete."
