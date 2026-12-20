/**
 * Robust clipboard utility with multiple fallback strategies
 * Handles various browser environments and security contexts
 */

export interface CopyResult {
  success: boolean;
  method: 'clipboard-api' | 'execCommand' | 'fallback';
  error?: string;
}

/**
 * Copy text to clipboard with multiple fallback strategies
 * @param text - Text to copy to clipboard
 * @returns Promise<CopyResult> - Result object with success status and method used
 */
export async function copyToClipboard(text: string): Promise<CopyResult> {
  if (!text || text.trim() === '') {
    return {
      success: false,
      method: 'fallback',
      error: 'No text provided'
    };
  }

  // Strategy 1: Modern Clipboard API (preferred)
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    try {
      await navigator.clipboard.writeText(text);
      return {
        success: true,
        method: 'clipboard-api'
      };
    } catch (error) {
      console.warn('Clipboard API failed:', error);
      // Continue to fallback methods
    }
  }

  // Strategy 2: Legacy execCommand (for older browsers)
  try {
    const result = await copyWithExecCommand(text);
    if (result.success) {
      return result;
    }
  } catch (error) {
    console.warn('execCommand failed:', error);
    // Continue to fallback methods
  }

  // No further automatic strategy exists: dispatching a synthetic copy
  // event does not write to the system clipboard, so reporting success
  // here would tell the user the text was copied when it was not.
  // Complete fallback - return error
  return {
    success: false,
    method: 'fallback',
    error: 'All copy methods failed. Please copy the text manually.'
  };
}

/**
 * Copy using legacy execCommand method
 */
async function copyWithExecCommand(text: string): Promise<CopyResult> {
  return new Promise((resolve) => {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.style.position = 'fixed';
    textarea.style.left = '-9999px';
    textarea.style.top = '-9999px';
    textarea.style.opacity = '0';
    textarea.setAttribute('readonly', '');

    document.body.appendChild(textarea);

    try {
      textarea.select();
      textarea.setSelectionRange(0, text.length);

      const successful = document.execCommand('copy');

      if (successful) {
        resolve({
          success: true,
          method: 'execCommand'
        });
      } else {
        resolve({
          success: false,
          method: 'execCommand',
          error: 'execCommand returned false'
        });
      }
    } catch (error) {
      resolve({
        success: false,
        method: 'execCommand',
        error: error instanceof Error ? error.message : 'execCommand failed'
      });
    } finally {
      document.body.removeChild(textarea);
    }
  });
}

/**
 * Check if clipboard functionality is available
 */
export function isClipboardSupported(): boolean {
  return !!(
    (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') ||
    typeof document !== 'undefined'
  );
}

/**
 * Get the best available clipboard method
 */
export function getBestClipboardMethod(): 'clipboard-api' | 'execCommand' | 'none' {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    return 'clipboard-api';
  }

  if (typeof document !== 'undefined') {
    return 'execCommand';
  }

  return 'none';
}
