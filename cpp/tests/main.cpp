/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <catch2/catch_session.hpp>
#include <petscsys.h>

int main(int argc, char* argv[])
{
    // PETSc initializes MPI
    PetscCall(PetscInitializeNoArguments());

    Catch::Session session;

    // Every rank runs the tests in the same order
    session.configData().runOrder = Catch::TestRunOrder::Declared;

    const int result = session.run(argc, argv);

    PetscCall(PetscFinalize());

    return result;
}
