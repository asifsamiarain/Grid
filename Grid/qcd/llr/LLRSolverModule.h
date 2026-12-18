/*************************************************************************************

Grid physics library, www.github.com/paboyle/Grid

Source file: LLRSolverModule.h

Copyright (C) 2026

Author: Ryan Hill <Ryan.Hill@ed.ac.uk>
Author: Ilektra Christidi <ilektra.christidi@ucl.ac.uk>

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

See the full license in the file "LICENSE" in the top level distribution
directory
*************************************************************************************/
/*  END LEGAL */

#pragma once
#include <string>

#include <Grid/qcd/llr/LLRSolver.h>
#include <Grid/qcd/observables/hmc_observable.h>
#include <Grid/qcd/modules/ObservableModules.h>

NAMESPACE_BEGIN(Grid);

/*! @brief Serializable checkpoint entry for an individual LLR solver.
 *
 * Associates a unique solver name with its checkpoint state.
 *
 * The name identifies the solver during checkpoint restoration,
 * alloting solver states to be restored independently of their
 * registration order.
 *
 * The state contains the solver phase, iteration counter,
 * remaining trajectories, accumulated action, and information
 * from the most recent LLR update.
 *
 * Multiple entries can be stored in a vector to support an
 * arbitrary number of LLR solvers.
 */
struct LLRCheckpointEntry : Serializable
{
  GRID_SERIALIZABLE_CLASS_MEMBERS(
      LLRCheckpointEntry,
      std::string, name,
      LLRSolverCheckpointState, state
  );
};

/*! @brief Runtime registry entry for an individual LLR solver.
 *
 * Associates a unique solver name with functions for retrieving
 * and restoring its internal state.
 *
 * The callbacks allow solvers with different updater types
 * (e.g. Robbins-Monro, Newton-Raphson, or a user-defined updater)
 * to be handled through a common checkpoint interface.
 *
 * Unlike LLRCheckpointEntry, this structure is not serializable.
 * It stores runtime functions rather than checkpoint data.
 */
struct LLRCheckpointRegistryEntry
{
  std::string name;
  std::function<LLRSolverStatus()> get_state;
  std::function<void(const LLRSolverStatus &)> restore_state;
};

/*! @brief Serializable checkpoint data for multiple LLR solvers.
 *
 * Stores the checkpoint trajectory, current constrained-action
 * parameter a, and the states of all registered LLR solvers.
 *
 * Each solver is identified by a unique name, allowing its state
 * to be restored independently of registration order.
 */
struct LLRCheckpointData : Serializable
{
  GRID_SERIALIZABLE_CLASS_MEMBERS(
      LLRCheckpointData,
      int, trajectory,
      RealD, current_a,
      std::vector<LLRCheckpointEntry>, solvers
  );
};


inline void LogLLRSolverUpdate(const LLRSolverUpdate &update,
			       const std::string &context)
{
  std::cout << GridLogMessage << "[LLRSolver" << context << "] trajectory: " << update.trajectory
            << ", iteration: " << update.iteration
            << ", mean action: " << update.mean_action
            << ", residual: " << update.residual
            << ", a: " << update.previous_a << " -> " << update.updated_a << std::endl;
}

template <class LLRSolver>
class LLRActionLogger : public HmcObservable<typename LLRSolver::Field> {

public:
  typedef typename LLRSolver::Field Field;
  
  LLRActionLogger(LLRSolver &solver) : solver_(solver) {}

  virtual void TrajectoryComplete(int trajectory, Field &U,
                                  GridSerialRNG &, GridParallelRNG &)
  {
    int previous_iteration = solver_.status().iteration;
    solver_.record_configuration(trajectory, U);
    report_update(previous_iteration);
  }

  virtual void TrajectoryComplete(int trajectory,
                                  ConfigurationBase<Field> &configuration,
                                  GridSerialRNG &, GridParallelRNG &,
                                  bool)
  {
    int previous_iteration = solver_.status().iteration;
    solver_.record_configuration(trajectory, configuration);
    report_update(previous_iteration);
  }

  std::vector<std::pair<int, RealD> > getMeanActionVector()
  {
    std::vector<std::pair<int, RealD> > out;
    out = mean_action_;
    return out;
  }

  std::vector<std::pair<int, RealD> > getAVector()
  {
    std::vector<std::pair<int, RealD> > out;
    out = a_;
    return out;
  }


private:
  LLRSolver &solver_;
  std::vector<std::pair<int, RealD> > mean_action_;
  std::vector<std::pair<int, RealD> > a_;

  void report_update(int previous_iteration)
  {
    LLRSolverStatus status = solver_.status();
    if (status.iteration == previous_iteration)
    {
      return;
    }

    LogLLRSolverUpdate(status.last_update, "");
    mean_action_.push_back(std::pair<int, RealD>(status.last_update.trajectory, status.last_update.mean_action));
    a_.push_back(std::pair<int, RealD>(status.last_update.trajectory, status.last_update.previous_a));
    std::cout << GridLogMessage << "[Action Parameters]" << std::endl;
    std::cout << solver_.action_.LogParameters();
  }
};



template <class LLRSolver>
class LLRSolverModule
  : public ObservableModule<LLRActionLogger<LLRSolver>, NoParameters> {
public:
  typedef typename LLRSolver::Field Field;

  typedef ObservableModule<LLRActionLogger<LLRSolver>, NoParameters> ObsBase;
  using ObsBase::ObsBase;

  LLRSolverModule(LLRSolver &solver): ObsBase(NoParameters()) {
    this->ObservablePtr.reset(new LLRActionLogger<LLRSolver>(solver));
  }
  
  virtual void initialize(){}
};


/*! @brief Registry for checkpointing multiple LLR solvers.
 *
 * Allows LLR solvers with different updater types to be
 * registered using a unique name.
 */
class LLRCheckpointRegistry {
public:
  /*! @brief Register an LLR solver for checkpointing.
   *
   * Associates a unique name with the solver's state
   * extraction and restoration functions.
   *
   * @param[in] name: unique identifier for the solver
   * @param[in] solver: reference to the LLR solver
   */
  template <class SolverType>
  void register_solver(const std::string &name, SolverType &solver)
  {
    LLRCheckpointRegistryEntry entry;

    entry.name = name;

    // Capture the original solver by reference.
    entry.get_state = [&solver] () {return solver.status();};

    // Restore the saved solver state.
    entry.restore_state = [&solver] (const LLRSolverStatus &state) {solver.restore_state(state);};

    solvers_.push_back(std::move(entry));
  }

  /*! @brief Return the registered LLR solvers.
   *
   * Provides read-only access to the registry entries,
   * allowing the LLR checkpointer to retrieve the state
   * of each registered solver.
   *
   * @returns A constant reference to the registered solver entries
   */
  const std::vector<LLRCheckpointRegistryEntry> &solvers() const
  {
    return solvers_;
  }

  /*! @brief Register the shared constrained action.
   *
   * Provides callbacks for retrieving and restoring the
   * constrained-action parameter a.
   *
   * @param[in] action: reference to the shared constrained action
   */
  template <class ActionType>
  void register_action(ActionType &action)
  {
    // Retrieve the current value of a.
    get_current_a_ = [&action] () {return action.parameters().a;};

    // Restore the saved value of a.
    set_current_a_ = [&action] (RealD a) {action.set_a(a);};
  }

  /*! @brief Return the current constrained-action parameter.
   *
   * @returns The current value of a
   */
  RealD current_a() const
  {
    assert(get_current_a_);
    return get_current_a_();
  }

  /*! @brief Restore the constrained-action parameter a.
   *
   * Sets the live constrained-action parameter to the value
   * stored in the LLR checkpoint.
   *
   * @param[in] a: saved constrained-action parameter
   */
  void restore_a(RealD a) const
  {
    assert(set_current_a_);
    set_current_a_(a);
  }

private:
  std::vector<LLRCheckpointRegistryEntry> solvers_;
  // Callback for retrieving the live constrained-action parameter.
  std::function<RealD()> get_current_a_;
  // Callback for restoring the shared constrained-action parameter.
  std::function<void(RealD)> set_current_a_;
};

/*! @brief HMC observable for checkpointing a dynamic collection of LLR solvers.
 *
 * Uses an LLRCheckpointRegistry to access the states of all
 * registered LLR solvers independently of their updater types.
 *
 * @tparam GaugeField The gauge-field type used by the HMC observable
 */
template <class GaugeField>
class LLRCheckpointer : public HmcObservable<GaugeField> {
public:
  typedef GaugeField Field;

  /*! @brief Construct an LLR checkpointer for multiple solvers.
   *
   * Uses a registry containing references to the LLR solvers
   * whose states must be saved and restored.
   *
   * @param[in] registry: registry of LLR solvers
   * @param[in] save_interval: checkpoint interval in trajectories
   * @param[in] prefix: prefix used for LLR checkpoint filenames
   */
  LLRCheckpointer(LLRCheckpointRegistry &registry,
                  int save_interval,
                  const std::string &prefix = "ckpoint_llr")
      : registry_(registry),
        save_interval_(save_interval),
        prefix_(prefix)
  {}

  // Required by HmcObservable
  virtual void TrajectoryComplete(
      int trajectory,
      Field &,
      GridSerialRNG &,
      GridParallelRNG &)
  {
    write_checkpoint(trajectory);
  }

  // This is the version used by the current HMC path
  virtual void TrajectoryComplete(
      int trajectory,
      ConfigurationBase<Field> &,
      GridSerialRNG &,
      GridParallelRNG &,
      bool)
  {
    write_checkpoint(trajectory);
  }

  /*! @brief Restore the states of all registered LLR solvers.
   *
   * Reads the LLR checkpoint corresponding to the requested
   * trajectory and validates its trajectory number.
   *
   * Each saved solver state is matched to a registered solver
   * using its unique name, independently of registration order.
   *
   * Restores the solver states and the current constrained-action
   * parameter a.
   *
   * @param[in] trajectory: the checkpoint trajectory to restore
   */
  void CheckpointRestore(int trajectory) override
  {
    std::ostringstream filename;
    filename << prefix_ << "." << trajectory;

    LLRCheckpointData checkpoint;

    // Read the serialized LLR checkpoint.
    XmlReader reader(filename.str());
    read(reader, "LLRCheckpoint", checkpoint);

    // Verify that the checkpoint belongs to the requested trajectory.
    if (checkpoint.trajectory != trajectory)
    {
      std::cout << GridLogError
                << "LLR checkpoint trajectory mismatch: requested "
                << trajectory
                << ", file contains "
                << checkpoint.trajectory
                << std::endl;
      abort();
    }

    // Check that all registered solvers are represented.
    if (checkpoint.solvers.size() != registry_.solvers().size())
    {
      std::cout << GridLogError
                << "LLR checkpoint solver count mismatch"
                << std::endl;
      abort();
    }

    // Restore each registered solver using its unique name.
    for (const auto &entry : registry_.solvers())
    {
      const LLRCheckpointEntry *saved = nullptr;

      // Find the checkpoint entry matching this solver.
      for (const auto &checkpoint_entry : checkpoint.solvers)
      {
        if (checkpoint_entry.name == entry.name)
        {
          if (saved != nullptr)
          {
            std::cout << GridLogError
                      << "Duplicate LLR checkpoint solver name: "
                      << entry.name
                      << std::endl;
            abort();
          }
          saved = &checkpoint_entry;
        }
      }

      // Every registered solver must have a matching checkpoint entry.
      if (saved == nullptr)
      {
        std::cout << GridLogError
                  << "Missing LLR checkpoint state for solver: "
                  << entry.name
                  << std::endl;
        abort();
      }

      // Convert the serialized state and restore the solver.
      entry.restore_state(restoreLLRSolverCheckpointState(saved->state));
    }

    // Restore the live constrained-action parameter.
    registry_.restore_a(checkpoint.current_a);

    std::cout << GridLogMessage
              << "LLR checkpoint restored: "
              << filename.str()
              << ", trajectory=" << checkpoint.trajectory
              << ", a=" << checkpoint.current_a
              << ", solvers=" << checkpoint.solvers.size()
              << std::endl;
  }

private:
  /*! @brief Write the checkpoint states of all registered LLR solvers.
   *
   * Saves the trajectory number, current constrained-action parameter,
   * and the states of all solvers registered with LLRCheckpointRegistry.
   *
   * Each solver state is stored together with its unique name.
   *
   * Checkpoints are written at the same trajectory interval as
   * the standard HMC gauge and RNG checkpointer.
   *
   * @param[in] trajectory: the completed trajectory number
   */
  void write_checkpoint(int trajectory)
  {
    // Check whether this trajectory requires a checkpoint.
    if ((trajectory % save_interval_) != 0)
      return;

    LLRCheckpointData checkpoint;

    checkpoint.trajectory = trajectory;

    // Save the current constrained-action parameter.
    // This assumes all registered solvers share the same action.
    checkpoint.current_a = registry_.current_a();

    // Save the state of every registered LLR solver.
    for (const auto &entry : registry_.solvers())
    {
      LLRCheckpointEntry solver_entry;

      // Store the unique solver identifier.
      solver_entry.name = entry.name;

      // Convert the runtime solver status into serializable data.
      solver_entry.state = makeLLRSolverCheckpointState(entry.get_state());

      checkpoint.solvers.push_back(solver_entry);
    }

    // Construct the trajectory-numbered checkpoint filename.
    std::ostringstream filename;
    filename << prefix_ << "." << trajectory;

    // Write the checkpoint using sufficient RealD precision.
    XmlWriter writer(filename.str());
    writer.setPrecision(17);

    write(writer, "LLRCheckpoint", checkpoint);

    std::cout << GridLogMessage
              << "LLR checkpoint written: "
              << filename.str()
              << ", solvers=" << checkpoint.solvers.size()
              << std::endl;
  }

  LLRCheckpointRegistry &registry_; ///< @brief Registry of LLR solvers
  int save_interval_;
  std::string prefix_;
};

/*! @brief HMC observable module for checkpointing multiple LLR solvers.
 *
 * Wraps LLRCheckpointer and registers it with the Grid HMC
 * observable infrastructure.
 *
 * The registered solvers are accessed through LLRCheckpointRegistry,
 * allowing an arbitrary number of solvers with different updater
 * types to be checkpointed.
 *
 * @tparam GaugeField The gauge-field type used by HMC
 */
template <class GaugeField>
class LLRCheckpointerModule : public ObservableModule<LLRCheckpointer<GaugeField>, NoParameters> {
public:
  typedef LLRCheckpointer<GaugeField> Checkpointer;
  typedef ObservableModule<Checkpointer, NoParameters> ObsBase;

  /*! @brief Construct the LLR checkpointer module.
   *
   * Creates the underlying LLRCheckpointer using the
   * supplied registry and checkpoint parameters.
   *
   * @param[in] registry: registry containing the LLR solvers
   * @param[in] save_interval: checkpoint interval in trajectories
   * @param[in] prefix: prefix used for LLR checkpoint filenames
   */
  LLRCheckpointerModule(
      LLRCheckpointRegistry &registry,
      int save_interval,
      const std::string &prefix = "ckpoint_llr")
      : ObsBase(NoParameters())
  {
    this->ObservablePtr.reset(
        new Checkpointer(
            registry,
            save_interval,
            prefix));
  }

  /*! @brief Initialise the LLR checkpointer module.
   *
   * No additional initialisation is required because the
   * checkpointer is constructed in the module constructor.
   */
  virtual void initialize() {}
};

NAMESPACE_END(Grid);

