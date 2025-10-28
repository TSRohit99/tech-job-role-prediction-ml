import { Metadata } from 'next'
import { ReactNode } from 'react'

export const metadata: Metadata = {
  title: 'Tech Job Role Predictor',
  description: 'Predict your ideal job role based on your tech skills',
}

interface RootLayoutProps {
  children: ReactNode
}

export default function RootLayout({ children }: RootLayoutProps) {
  return (
    <html lang="en">
      <body style={{ 
        margin: 0, 
        padding: 0, 
        backgroundColor: 'white', 
        color: 'black',
        fontFamily: 'Arial, sans-serif'
      }}>
        {children}
      </body>
    </html>
  )
}