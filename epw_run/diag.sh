#!/bin/bash
echo "=== A. Which QE binaries exist ==="
for bin in pw.x ph.x epw.x; do
    sys=$(which $bin 2>/dev/null)
    loc=$(find /data/local/nhsystem/kali-arm64/root/q-e-qe-7.3.1 -name $bin -type f 2>/dev/null | head -1)
    echo "  $bin: system=$sys  local=$loc"
done

echo ""
echo "=== B. Test system pw.x (actual run, not --version) ==="
mkdir -p /tmp/qe_test
cat > /tmp/qe_test/t.in << 'EOF'
&CONTROL
  calculation='scf'
  prefix='t'
  outdir='/tmp/qe_test'
  pseudo_dir='./pseudo'
/
&SYSTEM
  ibrav=3
  celldm(1)=6.238
  nat=1
  ntyp=1
  ecutwfc=20.0
  ecutrho=160.0
  occupations='smearing'
  smearing='mv'
  degauss=0.03
/
&ELECTRONS
  conv_thr=1.0d-6
/
ATOMIC_SPECIES
  Nb 92.90637 Nb.pbe-spn-kjpaw_psl.1.0.0.UPF
ATOMIC_POSITIONS crystal
  Nb 0.0 0.0 0.0
K_POINTS automatic
  2 2 2 0 0 0
EOF

export UCX_TLS=self,sm,tcp
export OMPI_MCA_btl=self,vader,tcp

timeout 120 /usr/bin/pw.x < /tmp/qe_test/t.in > /tmp/qe_test/t.out 2>&1
if grep -q "JOB DONE" /tmp/qe_test/t.out; then
    echo "  system pw.x: WORKS"
else
    echo "  system pw.x: FAILED (last 10 lines:)"
    tail -10 /tmp/qe_test/t.out | sed 's/^/    /'
fi

echo ""
echo "=== C. Test local pw.x ==="
LOCAL_PW=/data/local/nhsystem/kali-arm64/root/q-e-qe-7.3.1/bin/pw.x
if [ -x "$LOCAL_PW" ]; then
    timeout 120 $LOCAL_PW < /tmp/qe_test/t.in > /tmp/qe_test/t2.out 2>&1
    if grep -q "JOB DONE" /tmp/qe_test/t2.out; then
        echo "  local pw.x: WORKS"
    else
        echo "  local pw.x: FAILED (last 10 lines:)"
        tail -10 /tmp/qe_test/t2.out | sed 's/^/    /'
    fi
else
    echo "  local pw.x: NOT FOUND at $LOCAL_PW"
    echo "  checking bin dir contents:"
    ls /data/local/nhsystem/kali-arm64/root/q-e-qe-7.3.1/bin/ 2>/dev/null | head -20
fi

echo ""
echo "=== D. MPI sanity ==="
which mpirun 2>/dev/null && mpirun --version 2>&1 | head -2 || echo "  mpirun: NOT FOUND"
