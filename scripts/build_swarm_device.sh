#!/bin/bash
set -eo pipefail
cd /home/sarthaksharma/antigravity

module swap PrgEnv-nvidia PrgEnv-gnu || true
module load cuda/13.0 craype-accel-nvidia80 || true
module unload darshan xalt || true

if [ ! -d petsc-swarm-device/.git ]; then
  git clone --depth 1 -b jpusztay/feature-swarm-device https://gitlab.com/petsc/petsc.git petsc-swarm-device
fi

cd petsc-swarm-device
export PETSC_DIR=$PWD
export PETSC_ARCH=arch-polaris-cuda-opt

./configure \
  --with-cc=cc \
  --with-cxx=CC \
  --with-fc=0 \
  --with-cuda=1 \
  --with-cuda-arch=80 \
  --with-debugging=0 \
  COPTFLAGS="-O3" \
  CXXOPTFLAGS="-O3" \
  CUDAOPTFLAGS="-O3" \
  --with-mpiexec=mpiexec

make PETSC_DIR=$PETSC_DIR PETSC_ARCH=$PETSC_ARCH -j12 all

cd /home/sarthaksharma/antigravity
cat << 'MEOF' > Makefile.ex14cu
PETSC_DIR = /home/sarthaksharma/antigravity/petsc-swarm-device
PETSC_ARCH = arch-polaris-cuda-opt
include ${PETSC_DIR}/lib/petsc/conf/variables
include ${PETSC_DIR}/lib/petsc/conf/rules

ex14cu: ex14cu.o
	-${CLINKER} -o ex14cu ex14cu.o ${PETSC_DM_LIB}
	${RM} ex14cu.o
MEOF

if ! make -f Makefile.ex14cu ex14cu; then
  cd /home/sarthaksharma/antigravity/petsc-swarm-device
  make -f gmakefile.test PETSC_ARCH=arch-polaris-cuda-opt arch-polaris-cuda-opt/tests/dm/impls/swarm/tests/ex14cu
  cp arch-polaris-cuda-opt/tests/dm/impls/swarm/tests/ex14cu /home/sarthaksharma/antigravity/ex14cu
fi

ls -lh /home/sarthaksharma/antigravity/ex14cu
echo "===SWARM_DEVICE_BUILD_SUCCESS==="
