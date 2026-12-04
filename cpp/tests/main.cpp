/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <catch2/catch_session.hpp>
#include <mpi.h>

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    Catch::Session session;

    // Every rank runs the tests in the same order
    session.configData().runOrder = Catch::TestRunOrder::Declared;

    const int result = session.run(argc, argv);

    MPI_Finalize();

    return result;
}
