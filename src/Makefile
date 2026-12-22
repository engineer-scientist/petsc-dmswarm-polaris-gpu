PETSC_DIR ?= /home/sarthaksharma/grokbot-sp/petsc
PETSC_ARCH ?= arch-polaris-cuda-opt
include ${PETSC_DIR}/lib/petsc/conf/variables
include ${PETSC_DIR}/lib/petsc/conf/rules

ex14: ex14.o
	-${CLINKER} -o ex14 ex14.o ${PETSC_DM_LIB}
	${RM} ex14.o
