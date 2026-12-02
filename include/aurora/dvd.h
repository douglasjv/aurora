#ifndef AURORA_DVD_H
#define AURORA_DVD_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>
#include <dolphin/types.h>

/**
 * Open a GC/Wii disc image for use by the DVD API.
 * Must be called before DVDInit().
 * Returns true on success, false on failure.
 */
bool aurora_dvd_open(const char* disc_path);

/**
 * Close the disc image and free all resources.
 */
void aurora_dvd_close(void);

/**
 * OVERLAY FILES!
 *
 * Overlay files allow you to replace and add ("overlay") files that are present in the loaded DVD.
 * The way this works is pretty simple: you provide some callbacks and a list of files.
 * When an overlaid file gets read, your callbacks get called instead of pulling from the underlying DVD.
 *
 * Original disc EntryNums are not touched by the overlay system. New files and directories
 * are assigned stable EntryNums by Aurora.
 */

/**
 * \brief A single file to be overlaid over the DVD files.
 *
 * You do not need to concern yourself with providing entries for directories. They are automatically merged
 * and created where necessary.
 */
typedef struct AuroraOverlayFile {
  /**
   * \brief Absolute file path of this file.
   *
   * Must be in the form "/foo/bar/baz.txt", note the leading slash.
   */
  const char* fileName;

  /**
   * \brief Userdata pointer that will be passed to the callback when this file is opened.
   */
  void* userData;

  /**
   * \brief Size of this file, in bytes.
   *
   * While this is of type size_t, file sizes larger than u32 are not currently supported.
   */
  size_t size;

} AuroraOverlayFile;

/**
 * \brief Callbacks to implement overlay files.
 *
 * Callbacks may be ran from any thread at any time. Make sure they're thread safe!
 */
typedef struct AuroraOverlayCallbacks {
  /**
   * Called when a new file has been opened.
   *
   * Returns an opaque handle that will be passed to the remaining callbacks. Receives the userdata specified in
   * the AuroraOverlayFile.
   */
  void* (*open)(void* userdata);

  /**
   * Close a file handle previously returned from the open callback.
   */
  void (*close)(void* handle);

  /**
   * Read data from a file handle.
   *
   * Returns the amount of data read, or -1 on error.
   */
  int64_t (*read)(void* handle, uint8_t* buf, size_t len);

  /**
   * Seek to a position in a file handle.
   *
   * Returns the resulting position, or -1 on error.
   */
  int64_t (*seek)(void* handle, int64_t offset, int32_t whence);
} AuroraOverlayCallbacks;

/**
 * \brief Specify callbacks for overlaid files.
 */
void aurora_dvd_overlay_callbacks(const AuroraOverlayCallbacks* callbacks);

/**
 * \brief Specify a set of overlay files to be used by the DVD layer.
 *
 * Calling this function immediately applies the new files and rebuilds the FST, replacing any
 * previously specified set. It may be called again at runtime; FST reads and overlay opens are
 * serialized against the rebuild, and previously assigned EntryNums are stable per path. Files
 * removed by a re-registration fail to open from then on (or revert to the underlying DVD file);
 * already-open handles are unaffected. Only call from one thread at a time.
 *
 * This function must be called *after* aurora_dvd_overlay_callbacks.
 *
 * @param files Array of AuroraOverlayFiles, one for every file being overlaid.
 * @param nFiles Amount of files in the array.
 * @param outEntryNums Optional output array receiving one EntryNum per input file. Unaccepted files receive -1.
 */
void aurora_dvd_overlay_files(const AuroraOverlayFile* files, size_t nFiles, s32* outEntryNums);

/**
 * \brief Gets the amount of FST entries present on the loaded game disc.
 *
 * This does not take overlay files into account.
 */
s32 aurora_dvd_base_entry_count();

/**
 * DRIVE TIMING
 *
 * By default a command ends as soon as its data is read: in the call when the worker thread is
 * not running, on the worker otherwise. A host that keeps its own clock (to run the game
 * deterministically, or to take the console drive's time) can decide instead when each command
 * ends. With timing set, every read and seek is performed in the call (the data is in place at
 * once) and the command block stays busy until the host calls aurora_dvd_finish for it, which
 * ends it as before: the block's state, its transferred size, and its callback, called from
 * aurora_dvd_finish. The synchronous calls (DVDReadPrio and the like) wait through `wait`, which
 * must let the host's clock run until the block is no longer busy. DVDCancel on a block still
 * waiting for its end cancels it at once; a later aurora_dvd_finish for it does nothing.
 */
struct DVDCommandBlock;

typedef struct AuroraDvdTiming {
  /** A command was performed: call aurora_dvd_finish(block) when it should end. `length` is
      the bytes read, 0 for a seek. */
  void (*defer)(struct DVDCommandBlock* block, u32 command, u32 length, void* user);
  /** A synchronous call waits for `block`: return after the clock has moved on. */
  void (*wait)(const struct DVDCommandBlock* block, void* user);
  void* user;
} AuroraDvdTiming;

/** Set (or with NULL, clear) the drive timing. Call before any command is issued. */
void aurora_dvd_set_timing(const AuroraDvdTiming* timing);

/** Ends a command the timing deferred. */
void aurora_dvd_finish(struct DVDCommandBlock* block);

#ifdef __cplusplus
}
#endif

#endif
