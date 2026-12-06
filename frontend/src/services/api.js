
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

// Send input to the ScamShield AI backend
export async function analyzeInput(payload) {
  console.log('ANALYSIS REQUEST:', payload)

  try {
    const response = await fetch(`${API_BASE_URL}/analyze`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    })

    console.log('API HTTP STATUS:', response.status)
    console.log('API RESPONSE OK:', response.ok)

    const data = await response.json().catch(() => ({}))

    console.log('API RESPONSE DATA:', data)
    console.log('API RESPONSE TYPE:', typeof data)

    if (!response.ok) {
      const detail =
        typeof data.detail === 'string'
          ? data.detail
          : 'Analysis request failed. Please try again.'

      throw new Error(detail)
    }

    if (!data || typeof data !== 'object') {
      throw new Error('Invalid response received from backend.')
    }

    return data

  } catch (error) {
    console.error('ANALYZE API ERROR:', error)
    throw error
  }
}

// Fetch previous analysis records
export async function fetchHistory(limit = 10, skip = 0) {
  try {
    const response = await fetch(
      `${API_BASE_URL}/history?limit=${limit}&skip=${skip}`
    )

    const data = await response.json().catch(() => ({}))

    console.log('HISTORY API RESPONSE:', data)

    if (!response.ok) {
      const detail =
        typeof data.detail === 'string'
          ? data.detail
          : 'Unable to load analysis history.'

      throw new Error(detail)
    }

    return data

  } catch (error) {
    console.error('HISTORY API ERROR:', error)
    throw error
  }
}
