static char help[] = "Serial host reference version of ex14cu.cu: pushes DMSwarm particles on a single process and migrates across DMPlex cells.\n\n";

/*
  Serial CPU counterpart to ex14cu.cu (jpusztay/feature-swarm-device).

  Runs on a single MPI rank in host memory using standard DMSwarmGetField() / DMSwarmRestoreField()
  accessors, executing the exact same explicit Euler particle push x += dt * v with box-wall
  reflection, cell-to-cell point location via DMSwarmMigrate(), and order-independent fixed-point
  mean + bit-pattern checksum reporting as the parallel/CUDA program ex14cu.cu.
*/

#include <petscdmplex.h>
#include <petscdmswarm.h>

typedef struct {
  PetscInt  dim;
  PetscReal dt;
  PetscReal lower[3];
  PetscReal upper[3];
} PushCtx;

static void PushPoint(const PushCtx *ctx, PetscReal x[], PetscReal v[])
{
  for (PetscInt d = 0; d < ctx->dim; ++d) {
    x[d] += ctx->dt * v[d];
    if (x[d] < ctx->lower[d]) {
      x[d] = (2.0 * ctx->lower[d]) - x[d];
      v[d] = -v[d];
    } else if (x[d] >= ctx->upper[d]) {
      x[d] = (2.0 * ctx->upper[d]) - x[d];
      v[d] = -v[d];
    }
  }
}

static PetscErrorCode PushParticlesSerial(DM sw, const PushCtx *ctx)
{
  PetscReal *x, *v;
  PetscInt   Np;

  PetscFunctionBeginUser;
  PetscCall(DMSwarmGetLocalSize(sw, &Np));
  PetscCall(DMSwarmGetField(sw, DMSwarmPICField_coor, NULL, NULL, (void **)&x));
  PetscCall(DMSwarmGetField(sw, "velocity", NULL, NULL, (void **)&v));
  for (PetscInt p = 0; p < Np; ++p) PushPoint(ctx, &x[p * ctx->dim], &v[p * ctx->dim]);
  PetscCall(DMSwarmRestoreField(sw, "velocity", NULL, NULL, (void **)&v));
  PetscCall(DMSwarmRestoreField(sw, DMSwarmPICField_coor, NULL, NULL, (void **)&x));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode InitializeVelocity(DM sw, const PushCtx *ctx)
{
  PetscReal *x, *v;
  PetscInt   Np;

  PetscFunctionBeginUser;
  PetscCall(DMSwarmGetLocalSize(sw, &Np));
  PetscCall(DMSwarmGetField(sw, DMSwarmPICField_coor, NULL, NULL, (void **)&x));
  PetscCall(DMSwarmGetField(sw, "velocity", NULL, NULL, (void **)&v));
  for (PetscInt p = 0; p < Np; ++p) {
    for (PetscInt d = 0; d < ctx->dim; ++d) {
      const PetscInt e = (d + 1) % ctx->dim;

      v[p * ctx->dim + d] = 2.0 * (x[p * ctx->dim + e] - 0.5 * (ctx->lower[e] + ctx->upper[e]));
    }
  }
  PetscCall(DMSwarmRestoreField(sw, "velocity", NULL, NULL, (void **)&v));
  PetscCall(DMSwarmRestoreField(sw, DMSwarmPICField_coor, NULL, NULL, (void **)&x));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ReportFieldSerial(DM sw, const char name[], PetscInt dim)
{
  const PetscReal  scale = 1099511627776.0; /* 2^40, fixed-point resolution of the mean */
  const PetscReal *a;
  PetscReal        lmin[3], lmax[3];
  PetscInt64       lsum[4] = {0, 0, 0, 0};
  PetscInt         Np;

  PetscFunctionBeginUser;
  PetscCall(DMSwarmGetLocalSize(sw, &Np));
  PetscCall(DMSwarmGetField(sw, name, NULL, NULL, (void **)&a));
  for (PetscInt d = 0; d < dim; ++d) {
    lmin[d] = PETSC_MAX_REAL;
    lmax[d] = PETSC_MIN_REAL;
  }
  for (PetscInt p = 0; p < Np; ++p) {
    for (PetscInt d = 0; d < dim; ++d) {
      const PetscReal val = a[p * dim + d];
      PetscInt64      bits;

      PetscCall(PetscMemcpy(&bits, &val, sizeof(bits)));
      lmin[d] = PetscMin(lmin[d], val);
      lmax[d] = PetscMax(lmax[d], val);
      lsum[d] += (PetscInt64)PetscRintReal(val * scale);
      lsum[3] += bits % 4294967291;
    }
  }
  PetscCall(DMSwarmRestoreField(sw, name, NULL, NULL, (void **)&a));
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "%s:\n", name));
  for (PetscInt d = 0; d < dim; ++d) PetscCall(PetscPrintf(PETSC_COMM_SELF, "  component %" PetscInt_FMT ": min %.8f max %.8f mean %.8f\n", d, (double)lmin[d], (double)lmax[d], (double)(lsum[d] / scale / Np)));
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "  checksum %" PetscInt64_FMT "\n", lsum[3]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM          dm, sw;
  PushCtx     ctx;
  PetscInt    nsteps = 10, N, N0;
  PetscMPIInt size;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
  PetscCheck(size == 1, PETSC_COMM_WORLD, PETSC_ERR_WRONG_MPI_SIZE, "ex14_serial is the single-process serial reference version; use ex14cu for MPI-parallel and CUDA GPU execution");

  ctx.dt = 0.03;
  PetscOptionsBegin(PETSC_COMM_WORLD, "", "Serial particle push options", "DMSWARM");
  PetscCall(PetscOptionsInt("-nsteps", "Number of push steps", NULL, nsteps, &nsteps, NULL));
  PetscCall(PetscOptionsReal("-dt", "Time step of the push", NULL, ctx.dt, &ctx.dt, NULL));
  PetscOptionsEnd();

  PetscCall(DMCreate(PETSC_COMM_WORLD, &dm));
  PetscCall(DMSetType(dm, DMPLEX));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMViewFromOptions(dm, NULL, "-dm_view"));
  PetscCall(DMGetDimension(dm, &ctx.dim));
  PetscCall(DMGetBoundingBox(dm, ctx.lower, ctx.upper));

  PetscCall(DMCreate(PETSC_COMM_WORLD, &sw));
  PetscCall(DMSetType(sw, DMSWARM));
  PetscCall(DMSetDimension(sw, ctx.dim));
  PetscCall(DMSwarmSetType(sw, DMSWARM_PIC));
  PetscCall(DMSwarmSetCellDM(sw, dm));
  PetscCall(DMSwarmRegisterPetscDatatypeField(sw, "velocity", ctx.dim, PETSC_REAL));
  PetscCall(DMSwarmFinalizeFieldRegister(sw));
  PetscCall(DMSetFromOptions(sw));
  PetscCall(DMSwarmInsertPointsUsingCellDM(sw, DMSWARMPIC_LAYOUT_GAUSS, 2));
  PetscCall(InitializeVelocity(sw, &ctx));
  PetscCall(DMViewFromOptions(sw, NULL, "-sw_view"));

  PetscCall(DMSwarmGetSize(sw, &N0));
  for (PetscInt step = 0; step < nsteps; ++step) {
    PetscCall(PushParticlesSerial(sw, &ctx));
    PetscCall(DMSwarmMigrate(sw, PETSC_TRUE));
    PetscCall(DMSwarmGetSize(sw, &N));
    PetscCheck(N == N0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Step %" PetscInt_FMT ": %" PetscInt_FMT " of %" PetscInt_FMT " particles were lost in the migration", step, N0 - N, N0);
  }

  PetscCall(PetscPrintf(PETSC_COMM_SELF, "%" PetscInt_FMT " particles after %" PetscInt_FMT " steps of dt %g\n", N, nsteps, (double)ctx.dt));
  PetscCall(ReportFieldSerial(sw, DMSwarmPICField_coor, ctx.dim));
  PetscCall(ReportFieldSerial(sw, "velocity", ctx.dim));

  PetscCall(DMDestroy(&sw));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}
